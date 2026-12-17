import os
import uuid
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict, Any
import stripe
from dotenv import load_dotenv
from sqlmodel import Session

load_dotenv()

# --- Stripe & 业务支付配置 ---
STRIPE_SECRET_KEY = os.getenv("STRIPE_SECRET_KEY", "")
STRIPE_WEBHOOK_SECRET = os.getenv("STRIPE_WEBHOOK_SECRET", "")
STRIPE_CURRENCY = os.getenv("STRIPE_CURRENCY", "usd").lower()
PLATFORM_FEE_RATE = float(os.getenv("PLATFORM_FEE_RATE", "0.05"))
SETTLEMENT_COOLDOWN_HOURS = int(os.getenv("SETTLEMENT_COOLDOWN_HOURS", "24"))
MIN_LIVE_DURATION_SECONDS = int(os.getenv("MIN_LIVE_DURATION_SECONDS", "30"))

# 取消违约金与时间窗口规则
NORMAL_CANCEL_FEE_CENTS = 50       # $0.50 (Stripe USD 最低可扣款额)
LATE_CANCEL_FEE_RATE = 0.30        # 临开播 <= 30 分钟取消扣 30%
LATE_CANCEL_WINDOW_MINUTES = 30
GRACE_CANCEL_SECONDS = 120         # 成单后 2 分钟内取消按普通取消费 ($0.50) 防误触
MIN_ORDER_AMOUNT_CENTS = 100       # 最低发布金额 $1.00
AUTH_LEAD_DAYS = 5                 # 超过 5 天的远期单延迟至开播前 24h 冻结
DEFERRED_AUTH_HOURS_BEFORE = 24
PENDING_BOOKING_TIMEOUT_MINUTES = 5
EPHEMERAL_KEY_API_VERSION = "2024-06-20"

IS_STRIPE_CONFIGURED = bool(
    STRIPE_SECRET_KEY
    and not STRIPE_SECRET_KEY.startswith("YOUR_STRIPE")
    and "你的密钥" not in STRIPE_SECRET_KEY
)

if IS_STRIPE_CONFIGURED:
    stripe.api_key = STRIPE_SECRET_KEY


def _get_stripe_client() -> stripe.StripeClient:
    return stripe.StripeClient(STRIPE_SECRET_KEY)


def create_connect_account_v2(user: Any) -> str:
    """使用 Stripe Accounts v2 创建 Express Recipient 收款账户 (适配 Separate Charges and Transfers)"""
    client = _get_stripe_client()
    account = client.v2.core.accounts.create(
        params={
            "display_name": user.nickname or user.username,
            "contact_email": user.email,
            "dashboard": "express",
            "identity": {"country": "us"},
            "defaults": {
                "responsibilities": {
                    "fees_collector": "application",
                    "losses_collector": "application",
                },
            },
            "configuration": {
                "recipient": {
                    "capabilities": {
                        "stripe_balance": {
                            "stripe_transfers": {"requested": True},
                        },
                    },
                },
            },
            "include": ["configuration.recipient", "identity", "defaults"],
        }
    )
    return account.id


def create_connect_onboarding_link_v2(
    account_id: str,
    refresh_url: str,
    return_url: str,
) -> str:
    """使用 Stripe Accounts v2 生成 Express Recipient Onboarding 链接"""
    client = _get_stripe_client()
    link = client.v2.core.account_links.create(
        params={
            "account": account_id,
            "use_case": {
                "type": "account_onboarding",
                "account_onboarding": {
                    "configurations": ["recipient"],
                    "refresh_url": refresh_url,
                    "return_url": return_url,
                },
            },
        }
    )
    return link.url


def is_connect_account_onboarded_v2(account_id: str) -> bool:
    """查询 Connect 账户是否已完成收款认证 (优先 Accounts v2，兼容 v1)"""
    try:
        client = _get_stripe_client()
        acc = client.v2.core.accounts.retrieve(
            account_id,
            params={"include": ["configuration.recipient", "requirements"]},
        )
        config = getattr(acc, "configuration", None)
        recipient = getattr(config, "recipient", None) if config else None
        caps = getattr(recipient, "capabilities", None) if recipient else None
        sb = getattr(caps, "stripe_balance", None) if caps else None
        transfers = getattr(sb, "stripe_transfers", None) if sb else None
        status = getattr(transfers, "status", None) if transfers else None
        if status == "active":
            return True
    except Exception as e:
        print(f"Notice fetching v2 Stripe account status ({account_id}): {e}")

    try:
        v1_acc = stripe.Account.retrieve(account_id)
        if getattr(v1_acc, "details_submitted", False) or getattr(v1_acc, "payouts_enabled", False):
            return True
    except Exception as e:
        print(f"Notice fetching v1 Stripe account status ({account_id}): {e}")

    return False


def dollars_to_cents(amount: float) -> int:
    """将美元浮点金额安全转换为整型美分"""
    return int(round(float(amount) * 100))


def cents_to_dollars(cents: int) -> float:
    return round(cents / 100.0, 2)


def calculate_fee_and_payout(
    captured_cents: int,
    fee_rate: Optional[float] = None,
) -> Tuple[int, int]:
    """
    计算平台抽佣与供给者实得金额 (Separate Charges and Transfers)
    默认抽佣比例由 PLATFORM_FEE_RATE 控制 (当前 5%)
    """
    if captured_cents <= 0:
        return 0, 0
    rate = PLATFORM_FEE_RATE if fee_rate is None else fee_rate
    fee_cents = int(round(captured_cents * rate))
    fee_cents = min(max(fee_cents, 0), captured_cents)
    payout_cents = captured_cents - fee_cents
    return fee_cents, payout_cents


def calculate_consumer_cancel_penalty_cents(
    amount_cents: int,
    order_created_at: datetime,
    start_time: Optional[datetime],
    now: Optional[datetime] = None,
) -> Tuple[int, str]:
    """
    计算消费者在 matched 状态下取消订单的违约金 (美分) 及规则代码:
    - 成单后 2 分钟内 (防误触): 普通取消费 $0.50 (不超过订单总额)
    - 超过 2 分钟且距开播 <= 30 分钟 (含已开播窗口): 30% 违约金 (最低 $0.50 保底，不超过总额)
    - 其他情况: 普通取消费 $0.50 (不超过订单总额)
    """
    if amount_cents <= 0:
        return 0, "zero_amount"

    now_dt = now or datetime.utcnow()
    since_created = (now_dt - order_created_at).total_seconds()
    if since_created <= GRACE_CANCEL_SECONDS:
        return min(NORMAL_CANCEL_FEE_CENTS, amount_cents), "grace_normal_fee"

    if start_time is None:
        is_late = True
    else:
        time_to_start_sec = (start_time - now_dt).total_seconds()
        is_late = time_to_start_sec <= LATE_CANCEL_WINDOW_MINUTES * 60

    if is_late:
        pct_fee = int(round(amount_cents * LATE_CANCEL_FEE_RATE))
        penalty = max(NORMAL_CANCEL_FEE_CENTS, pct_fee)
        return min(penalty, amount_cents), "late_cancel_30pct"

    return min(NORMAL_CANCEL_FEE_CENTS, amount_cents), "normal_fee"


def should_defer_authorization(
    start_time: Optional[datetime],
    now: Optional[datetime] = None,
) -> bool:
    """若预约开播时间距今超过 5 天，避免触及 Stripe 7 天预授权过期限制，延迟到开播前 24h 冻结"""
    if start_time is None:
        return False
    now_dt = now or datetime.utcnow()
    return (start_time - now_dt) > timedelta(days=AUTH_LEAD_DAYS)


def ensure_stripe_customer(user: Any, session: Session) -> str:
    """确保用户拥有 Stripe Customer ID"""
    if user.stripe_customer_id:
        return user.stripe_customer_id

    if not IS_STRIPE_CONFIGURED:
        user.stripe_customer_id = f"cus_mock_{user.id[:8]}"
        session.add(user)
        session.commit()
        return user.stripe_customer_id

    customer = stripe.Customer.create(
        email=user.email,
        name=user.nickname or user.username,
        metadata={"user_id": user.id},
    )
    user.stripe_customer_id = customer.id
    session.add(user)
    session.commit()
    return customer.id


def create_ephemeral_key_secret(customer_id: str) -> str:
    """为 Flutter PaymentSheet 创建短期 EphemeralKey"""
    if not IS_STRIPE_CONFIGURED:
        return f"ek_mock_{uuid.uuid4().hex[:16]}"

    ek = stripe.EphemeralKey.create(
        customer=customer_id,
        stripe_version=EPHEMERAL_KEY_API_VERSION,
    )
    return ek.secret or ""


def create_setup_intent_bundle(user: Any, session: Session) -> Dict[str, str]:
    """创建消费者绑卡所需的 SetupIntent + EphemeralKey + CustomerId"""
    customer_id = ensure_stripe_customer(user, session)

    if not IS_STRIPE_CONFIGURED:
        return {
            "client_secret": f"seti_mock_secret_{uuid.uuid4().hex[:12]}",
            "ephemeral_key": create_ephemeral_key_secret(customer_id),
            "customer_id": customer_id,
        }

    ephemeral_key = create_ephemeral_key_secret(customer_id)
    setup_intent = stripe.SetupIntent.create(
        customer=customer_id,
        payment_method_types=["card"],
        usage="off_session",
        metadata={"user_id": user.id},
    )
    return {
        "client_secret": setup_intent.client_secret or "",
        "ephemeral_key": ephemeral_key,
        "customer_id": customer_id,
    }


def sync_user_default_payment_method(
    user: Any,
    session: Session,
    payment_method_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    从 Stripe 同步用户默认付款卡信息，并设置到 Customer.invoice_settings.default_payment_method。
    返回 {has_payment_method, payment_method_id, card_brand, card_last4}
    """
    if not user.stripe_customer_id:
        return {
            "has_payment_method": False,
            "payment_method_id": None,
            "card_brand": None,
            "card_last4": None,
        }

    if not IS_STRIPE_CONFIGURED:
        pm_id = payment_method_id or user.default_payment_method_id or f"pm_mock_{user.id[:8]}"
        user.default_payment_method_id = pm_id
        user.card_brand = user.card_brand or "visa"
        user.card_last4 = user.card_last4 or "4242"
        session.add(user)
        session.commit()
        return {
            "has_payment_method": True,
            "payment_method_id": user.default_payment_method_id,
            "card_brand": user.card_brand,
            "card_last4": user.card_last4,
        }

    pm_obj = None
    if payment_method_id:
        pm_obj = stripe.PaymentMethod.retrieve(payment_method_id)
    else:
        pms = stripe.PaymentMethod.list(
            customer=user.stripe_customer_id,
            type="card",
            limit=5,
        )
        if pms and pms.data:
            # 取最新绑定的一张卡
            sorted_pms = sorted(pms.data, key=lambda x: getattr(x, "created", 0), reverse=True)
            pm_obj = sorted_pms[0]

    if not pm_obj:
        user.default_payment_method_id = None
        user.card_brand = None
        user.card_last4 = None
        session.add(user)
        session.commit()
        return {
            "has_payment_method": False,
            "payment_method_id": None,
            "card_brand": None,
            "card_last4": None,
        }

    pm_id = pm_obj.id
    card = getattr(pm_obj, "card", None)
    brand = getattr(card, "brand", None) if card else None
    last4 = getattr(card, "last4", None) if card else None

    # 设置为 Stripe Customer 的默认付款方式
    try:
        stripe.Customer.modify(
            user.stripe_customer_id,
            invoice_settings={"default_payment_method": pm_id},
        )
    except Exception as e:
        print(f"Notice updating Customer default_payment_method: {e}")

    user.default_payment_method_id = pm_id
    user.card_brand = brand
    user.card_last4 = last4
    session.add(user)
    session.commit()

    return {
        "has_payment_method": True,
        "payment_method_id": pm_id,
        "card_brand": brand,
        "card_last4": last4,
    }


def create_off_session_hold(
    order_id: int,
    amount_cents: int,
    currency: str,
    customer_id: str,
    payment_method_id: str,
    metadata: Dict[str, str],
    idempotency_key: str,
) -> Dict[str, Any]:
    """
    方案 2A: 供给者接单或远期单到期时，后台使用消费者已绑定的默认卡发起静默预授权冻结 (manual capture)
    """
    if not IS_STRIPE_CONFIGURED:
        return {
            "id": f"pi_mock_{order_id}_{uuid.uuid4().hex[:6]}",
            "status": "requires_capture",
            "latest_charge": None,
        }

    pi = stripe.PaymentIntent.create(
        amount=amount_cents,
        currency=currency,
        customer=customer_id,
        payment_method=payment_method_id,
        payment_method_types=["card"],
        capture_method="manual",
        off_session=True,
        confirm=True,
        transfer_group=f"order_{order_id}",
        metadata=metadata,
        idempotency_key=idempotency_key,
    )
    return {
        "id": pi.id,
        "status": pi.status,
        "latest_charge": getattr(pi, "latest_charge", None),
    }


def create_on_session_hold_intent(
    order_id: int,
    amount_cents: int,
    currency: str,
    customer_id: str,
    metadata: Dict[str, str],
    idempotency_key: str,
) -> Dict[str, str]:
    """
    Supply 预订路径: 创建前端 PaymentSheet 使用的手动请款 PaymentIntent + EphemeralKey
    """
    ephemeral_key = create_ephemeral_key_secret(customer_id)

    if not IS_STRIPE_CONFIGURED:
        pi_id = f"pi_mock_{order_id}_{uuid.uuid4().hex[:6]}"
        return {
            "payment_intent_id": pi_id,
            "client_secret": f"{pi_id}_secret_mock",
            "ephemeral_key": ephemeral_key,
            "customer_id": customer_id,
        }

    pi = stripe.PaymentIntent.create(
        amount=amount_cents,
        currency=currency,
        customer=customer_id,
        payment_method_types=["card"],
        capture_method="manual",
        setup_future_usage="off_session",
        transfer_group=f"order_{order_id}",
        metadata=metadata,
        idempotency_key=idempotency_key,
    )
    return {
        "payment_intent_id": pi.id,
        "client_secret": pi.client_secret or "",
        "ephemeral_key": ephemeral_key,
        "customer_id": customer_id,
    }


def retrieve_payment_intent_status(payment_intent_id: str) -> Dict[str, Any]:
    """查询 PaymentIntent 最新状态及付款方式"""
    if not IS_STRIPE_CONFIGURED:
        return {
            "id": payment_intent_id,
            "status": "requires_capture",
            "payment_method": None,
            "latest_charge": f"ch_mock_{payment_intent_id[-6:]}",
            "amount_capturable": None,
        }

    pi = stripe.PaymentIntent.retrieve(payment_intent_id)
    pm = getattr(pi, "payment_method", None)
    if pm and not isinstance(pm, str):
        pm = getattr(pm, "id", None)
    latest_charge = getattr(pi, "latest_charge", None)
    if latest_charge and not isinstance(latest_charge, str):
        latest_charge = getattr(latest_charge, "id", None)
    return {
        "id": pi.id,
        "status": pi.status,
        "payment_method": pm,
        "latest_charge": latest_charge,
        "amount_capturable": getattr(pi, "amount_capturable", None),
    }


def capture_payment_intent(
    payment_intent_id: str,
    amount_to_capture: Optional[int] = None,
    idempotency_key: Optional[str] = None,
) -> Dict[str, Any]:
    """执行全额或部分 Capture (手动请款)"""
    if not IS_STRIPE_CONFIGURED:
        return {
            "id": payment_intent_id,
            "status": "succeeded",
            "amount_received": amount_to_capture,
            "latest_charge": f"ch_mock_{uuid.uuid4().hex[:10]}",
        }

    kwargs: Dict[str, Any] = {}
    if amount_to_capture is not None:
        kwargs["amount_to_capture"] = amount_to_capture
    if idempotency_key:
        kwargs["idempotency_key"] = idempotency_key

    pi = stripe.PaymentIntent.capture(payment_intent_id, **kwargs)
    latest_charge = getattr(pi, "latest_charge", None)
    if latest_charge and not isinstance(latest_charge, str):
        latest_charge = getattr(latest_charge, "id", None)
    return {
        "id": pi.id,
        "status": pi.status,
        "amount_received": getattr(pi, "amount_received", amount_to_capture),
        "latest_charge": latest_charge,
    }


def cancel_payment_intent(
    payment_intent_id: str,
    idempotency_key: Optional[str] = None,
) -> Dict[str, Any]:
    """取消预授权并释放消费者冻结额度 (零手续费)"""
    if not IS_STRIPE_CONFIGURED:
        return {"id": payment_intent_id, "status": "canceled"}

    kwargs: Dict[str, Any] = {}
    if idempotency_key:
        kwargs["idempotency_key"] = idempotency_key

    pi = stripe.PaymentIntent.cancel(payment_intent_id, **kwargs)
    return {"id": pi.id, "status": pi.status}


def charge_off_session_immediate(
    order_id: int,
    amount_cents: int,
    currency: str,
    customer_id: str,
    payment_method_id: str,
    metadata: Dict[str, str],
    idempotency_key: str,
) -> Dict[str, Any]:
    """针对尚未预授权的远期单消费者取消时，直接离线扣除违约金"""
    if not IS_STRIPE_CONFIGURED:
        return {
            "id": f"pi_mock_pen_{order_id}",
            "status": "succeeded",
            "amount_received": amount_cents,
            "latest_charge": f"ch_mock_pen_{order_id}",
        }

    pi = stripe.PaymentIntent.create(
        amount=amount_cents,
        currency=currency,
        customer=customer_id,
        payment_method=payment_method_id,
        payment_method_types=["card"],
        capture_method="automatic",
        off_session=True,
        confirm=True,
        transfer_group=f"order_{order_id}",
        metadata=metadata,
        idempotency_key=idempotency_key,
    )
    latest_charge = getattr(pi, "latest_charge", None)
    if latest_charge and not isinstance(latest_charge, str):
        latest_charge = getattr(latest_charge, "id", None)
    return {
        "id": pi.id,
        "status": pi.status,
        "amount_received": getattr(pi, "amount_received", amount_cents),
        "latest_charge": latest_charge,
    }


def create_provider_transfer(
    order_id: int,
    amount_cents: int,
    currency: str,
    destination_connect_id: str,
    source_transaction: Optional[str],
    metadata: Dict[str, str],
    idempotency_key: str,
) -> Dict[str, Any]:
    """
    Separate Charges and Transfers: 将扣除平台抽佣后的款项转给供给者 Connect Express 账户。
    传入 source_transaction=charge_id 可关联原收款，避免测试/线上待清算余额不足导致报错。
    """
    if not IS_STRIPE_CONFIGURED:
        return {"id": f"tr_mock_{order_id}_{uuid.uuid4().hex[:6]}", "amount": amount_cents}

    kwargs: Dict[str, Any] = {
        "amount": amount_cents,
        "currency": currency,
        "destination": destination_connect_id,
        "transfer_group": f"order_{order_id}",
        "metadata": metadata,
        "idempotency_key": idempotency_key,
    }
    if source_transaction:
        kwargs["source_transaction"] = source_transaction

    transfer = stripe.Transfer.create(**kwargs)
    return {"id": transfer.id, "amount": transfer.amount}
