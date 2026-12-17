from fastapi import FastAPI, Query, Depends, HTTPException, status, UploadFile, File, Form, Request, Header
from fastapi.responses import HTMLResponse
from fastapi.security import OAuth2PasswordRequestForm, OAuth2PasswordBearer 
from typing import List, Optional, Union
from pydantic import ValidationError
from sqlmodel import Field, Session, SQLModel, create_engine, select, Relationship, col
from sqlalchemy import BigInteger, func, Index, text
from sqlalchemy.orm import aliased
import uvicorn
import uuid
import urllib.request
import time
import json
import os
import asyncio
import stripe
from dotenv import load_dotenv
from datetime import datetime, timedelta
import auth_utils
import payment_service as ps
from storage_utils import gcs_service
from jose import jwt, JWTError
import math

load_dotenv()

app = FastAPI(title="VisionUber API")
_housekeeping_task: Optional[asyncio.Task] = None

# --- 数据库配置 ---

DATABASE_URL = "postgresql://admin:admin@localhost:5432/vision_uber"
engine = create_engine(DATABASE_URL, echo=True)

def create_db_and_tables():
    #仅用于修改数据库，清库时使用，正常使用需要注释掉
    #SQLModel.metadata.drop_all(engine)
    
    with engine.connect() as conn:
        # 1. 尝试开启 PostGIS 空间数据库扩展
        try:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
            conn.commit()
            print("PostGIS extension enabled successfully.")
        except Exception as e:
            print("Notice when enabling PostGIS extension:", e)
            
        # 2. 数据库结构自动平滑迁移 (向下兼容已有旧表，补齐字段)
        alter_statements = [
            "ALTER TABLE task ADD COLUMN IF NOT EXISTS address_text VARCHAR;",
            "ALTER TABLE task ADD COLUMN IF NOT EXISTS place_id VARCHAR;",
            "ALTER TABLE task ADD COLUMN IF NOT EXISTS formatted_address VARCHAR;",
            "ALTER TABLE supply ADD COLUMN IF NOT EXISTS address_text VARCHAR;",
            "ALTER TABLE supply ADD COLUMN IF NOT EXISTS place_id VARCHAR;",
            "ALTER TABLE supply ADD COLUMN IF NOT EXISTS formatted_address VARCHAR;",
            "CREATE INDEX IF NOT EXISTS ix_task_place_id ON task (place_id);",
            "CREATE INDEX IF NOT EXISTS ix_supply_place_id ON supply (place_id);",
            'ALTER TABLE "user" ADD COLUMN IF NOT EXISTS stripe_customer_id VARCHAR;',
            'ALTER TABLE "user" ADD COLUMN IF NOT EXISTS stripe_connect_id VARCHAR;',
            'ALTER TABLE "user" ADD COLUMN IF NOT EXISTS stripe_connect_onboarded BOOLEAN DEFAULT FALSE;',
            'ALTER TABLE "user" ADD COLUMN IF NOT EXISTS default_payment_method_id VARCHAR;',
            'ALTER TABLE "user" ADD COLUMN IF NOT EXISTS card_brand VARCHAR;',
            'ALTER TABLE "user" ADD COLUMN IF NOT EXISTS card_last4 VARCHAR;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS currency VARCHAR DEFAULT \'usd\';',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS amount_cents INTEGER DEFAULT 0;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS captured_amount_cents INTEGER DEFAULT 0;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS platform_fee_cents INTEGER DEFAULT 0;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS provider_payout_cents INTEGER DEFAULT 0;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS payment_status VARCHAR DEFAULT \'unpaid\';',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS transfer_status VARCHAR DEFAULT \'none\';',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS stripe_payment_intent_id VARCHAR;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS stripe_charge_id VARCHAR;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS stripe_transfer_id VARCHAR;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS live_session_started_at TIMESTAMP;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS live_duration_seconds INTEGER DEFAULT 0;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS settlement_due_at TIMESTAMP;',
            'ALTER TABLE "order" ADD COLUMN IF NOT EXISTS dispute_reason VARCHAR;',
            'CREATE INDEX IF NOT EXISTS ix_order_stripe_pi ON "order" (stripe_payment_intent_id);',
            'UPDATE "order" SET status = \'paid\' WHERE status = \'paied\';',
            'UPDATE "order" SET amount_cents = CAST(ROUND(amount * 100) AS INTEGER) WHERE (amount_cents IS NULL OR amount_cents = 0) AND amount > 0;',
        ]
        for sql in alter_statements:
            try:
                conn.execute(text(sql))
                conn.commit()
            except Exception as e:
                print(f"Migration notice ({sql}):", e)

    SQLModel.metadata.create_all(engine)

def get_session():
    with Session(engine) as session:
        yield session

# --- 数据模型定义 ---

class Task(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger, description="任务唯一ID")
    user_id: str = Field(..., description="发布者ID")
    title: str = Field(..., description="任务标题")
    description: str = Field(None, description="详细描述")
    cover_image_url: Optional[str] = Field(None, description="封面图片URL")
    lat: float = Field(..., description="纬度")
    lng: float = Field(..., description="经度")
    address_text: Optional[str] = Field(default=None, description="人类可读地址描述")
    place_id: Optional[str] = Field(default=None, index=True, description="Google Place ID")
    formatted_address: Optional[str] = Field(default=None, description="格式化标准地址")
    budget: float = Field(..., description="预算")
    status: str = Field("created", description="状态: created, matched, live_start, live_end, paied, canceled, timeout")
    created_at: datetime = Field(...)
    valid_from: datetime = Field(...)
    valid_to: datetime = Field(...)

class Supply(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger)
    user_id: str
    title: str
    description: str
    cover_image_url: Optional[str] = Field(None, description="封面图片URL")
    lat: float
    lng: float
    address_text: Optional[str] = Field(default=None, description="人类可读地址描述")
    place_id: Optional[str] = Field(default=None, index=True, description="Google Place ID")
    formatted_address: Optional[str] = Field(default=None, description="格式化标准地址")
    rating: float
    price: float = Field(default=0.0, description="价格")
    status: str = Field(default="created", description="状态: created, matched, live_start, live_end, paied, canceled, timeout")
    created_at: datetime
    valid_from: datetime
    valid_to: datetime

class TaskRead(Task):
    nickname: Optional[str] = None
    avatar: Optional[str] = None
    distance_km: Optional[float] = Field(default=None, description="距当前位置的距离(km)")

class SupplyRead(Supply):
    nickname: Optional[str] = None
    avatar: Optional[str] = None
    distance_km: Optional[float] = Field(default=None, description="距当前位置的距离(km)")

class SocialAccount(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    provider: str = Field(index=True) # "google", "apple"
    provider_user_id: str = Field(index=True) # Google 里的 sub ID
    user_id: str = Field(foreign_key="user.id")
    user: Optional["User"] = Relationship(back_populates="social_accounts")

class User(SQLModel, table=True):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True, description="用户唯一ID")
    username: str = Field(index=True, unique=True, description="用户名")
    email: str = Field(index=True, unique=True, description="邮箱")
    nickname: Optional[str] = Field(default=None, description="用户昵称")
    hashed_password: Optional[str] = Field(None, description="加密后的密码")
    avatar: Optional[str] = Field(None, description="头像URL")
    status: str = Field(default="active", description="账号状态: active, suspended")
    stripe_customer_id: Optional[str] = Field(default=None, description="Stripe Customer ID (Consumer/付款方)")
    stripe_connect_id: Optional[str] = Field(default=None, description="Stripe Connected Account ID (Provider/收款方)")
    stripe_connect_onboarded: bool = Field(default=False, description="Stripe Connect KYC Onboarding 状态")
    default_payment_method_id: Optional[str] = Field(default=None, description="默认绑定支付卡 PaymentMethod ID")
    card_brand: Optional[str] = Field(default=None, description="默认支付卡品牌 (visa/mastercard等)")
    card_last4: Optional[str] = Field(default=None, description="默认支付卡后四位")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    
    # 关联多个三方账号
    social_accounts: List[SocialAccount] = Relationship(back_populates="user")

class Order(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger, description="订单ID")
    consumer_id: str = Field(..., description="消费者ID", index=True)
    provider_id: str = Field(..., description="服务者ID", index=True)
    task_id: Optional[int] = Field(default=None, description="关联的需求ID", sa_type=BigInteger)
    supply_id: Optional[int] = Field(default=None, description="关联的供给ID", sa_type=BigInteger)
    amount: float = Field(..., description="交易金额 (USD)")
    currency: str = Field(default="usd", description="币种")
    amount_cents: int = Field(default=0, description="订单金额 (美分)")
    captured_amount_cents: int = Field(default=0, description="实际扣款金额 (美分)")
    platform_fee_cents: int = Field(default=0, description="平台抽佣 (美分)")
    provider_payout_cents: int = Field(default=0, description="供给者实得 (美分)")
    status: str = Field(default="matched", description="状态: pending_payment, matched, live_start, live_end, pending_settlement, paid, disputed, canceled, timeout")
    payment_status: str = Field(default="unpaid", description="支付状态: unpaid, pending_payment, pending_auth, authorized, captured, partially_captured, canceled, refunded, failed")
    transfer_status: str = Field(default="none", description="打款状态: none, pending, transferred, held, reversed, failed")
    stripe_payment_intent_id: Optional[str] = Field(default=None, index=True, description="Stripe PaymentIntent ID")
    stripe_charge_id: Optional[str] = Field(default=None, description="Stripe Charge ID")
    stripe_transfer_id: Optional[str] = Field(default=None, description="Stripe Transfer ID")
    live_session_started_at: Optional[datetime] = Field(default=None, description="当前双人同框通话开始时间")
    live_duration_seconds: int = Field(default=0, description="累计双人同框有效通话秒数")
    settlement_due_at: Optional[datetime] = Field(default=None, description="24小时冷静期自动结算时间")
    dispute_reason: Optional[str] = Field(default=None, description="申诉止付原因")
    created_at: datetime = Field(default_factory=datetime.utcnow)

class PaymentLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger)
    order_id: Optional[int] = Field(default=None, sa_type=BigInteger, index=True)
    user_id: Optional[str] = Field(default=None, index=True)
    action: str = Field(..., description="资金操作类型: authorize, capture, partial_capture, cancel_auth, transfer, refund, dispute, webhook")
    amount_cents: int = Field(default=0)
    currency: str = Field(default="usd")
    stripe_object_id: Optional[str] = Field(default=None)
    idempotency_key: Optional[str] = Field(default=None)
    status: str = Field(default="succeeded")
    detail: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.utcnow)

class TaskLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger)
    task_id: int = Field(..., sa_type=BigInteger, index=True)
    operator_id: str = Field(..., description="操作人ID")
    action: str = Field(..., description="操作类型: create, cancel, match, etc.")
    previous_status: Optional[str] = Field(None, description="修改前状态")
    new_status: str = Field(..., description="修改后状态")
    created_at: datetime = Field(default_factory=datetime.utcnow)

class SupplyLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger)
    supply_id: int = Field(..., sa_type=BigInteger, index=True)
    operator_id: str = Field(..., description="操作人ID")
    action: str = Field(..., description="操作类型")
    previous_status: Optional[str] = Field(None)
    new_status: str = Field(...)
    created_at: datetime = Field(default_factory=datetime.utcnow)

class OrderLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger)
    order_id: int = Field(..., sa_type=BigInteger, index=True)
    operator_id: str = Field(..., description="操作人ID")
    action: str = Field(..., description="操作类型")
    previous_status: Optional[str] = Field(None)
    new_status: str = Field(...)
    created_at: datetime = Field(default_factory=datetime.utcnow)

class ChatMessage(SQLModel, table=True):
    # 添加复合索引以加速未读数计算
    # 场景: WHERE receiver_id = ? GROUP BY order_id HAVING id > ?
    # 索引覆盖: 直接在索引中完成计数，无需回表查询
    __table_args__ = (
        Index("idx_receiver_unread", "receiver_id", "order_id", "id"),
    )
    
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger)
    order_id: int = Field(..., index=True, sa_type=BigInteger, description="关联订单ID")
    sender_id: str = Field(..., index=True, description="发送者ID")
    receiver_id: str = Field(..., index=True, description="接收者ID")
    content: str = Field(..., description="消息内容")
    msg_type: str = Field(default="text", description="消息类型: text, image, etc.")
    client_timestamp: Optional[int] = Field(None, sa_type=BigInteger, description="客户端发送时间戳(ms)")
    created_at: datetime = Field(default_factory=datetime.utcnow, index=True, description="服务端入库时间")

class ChatMessageCreate(SQLModel):
    order_id: int
    content: str
    type: str = "text"
    timestamp: Optional[int] = None

class OrderReadStatus(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True, sa_type=BigInteger)
    order_id: int = Field(..., index=True, sa_type=BigInteger, description="关联订单ID")
    user_id: str = Field(..., index=True, description="用户ID")
    last_read_msg_id: int = Field(default=0, sa_type=BigInteger, description="最后读取的消息ID")
    updated_at: datetime = Field(default_factory=datetime.utcnow)

class ReadAckRequest(SQLModel):
    order_id: int
    latest_message_id: int

class UserInfo(SQLModel):
    id: str
    username: str
    nickname: Optional[str] = None
    avatar: Optional[str] = None

class UserProfilePublic(SQLModel):
    user_id: str = Field(description="用户ID")
    username: str = Field(description="用户名")
    nickname: Optional[str] = Field(None, description="用户昵称")
    avatar: Optional[str] = Field(None, description="头像URL")
    history_supplies_count: int = Field(0, description="历史发布供给数量")
    history_tasks_count: int = Field(0, description="历史发布需求数量")
    successful_deals_count: int = Field(0, description="历史成功的成单数")

class SetupIntentResponse(SQLModel):
    client_secret: str
    customer_id: str
    ephemeral_key: str

class ConnectAccountLinkResponse(SQLModel):
    url: str
    account_id: str

class StripeStatusResponse(SQLModel):
    has_customer_id: bool
    has_payment_method: bool = False
    card_brand: Optional[str] = None
    card_last4: Optional[str] = None
    has_connect_account: bool
    stripe_connect_onboarded: bool
    stripe_customer_id: Optional[str] = None
    stripe_connect_id: Optional[str] = None

class PaymentMethodSyncRequest(SQLModel):
    payment_method_id: Optional[str] = None

class DisputeRequest(SQLModel):
    reason: str = Field(..., min_length=2, description="申诉止付原因")

class AdminResolveRequest(SQLModel):
    action: str = Field(..., description="裁决动作: release, partial_capture, full_payout")
    capture_amount_cents: Optional[int] = Field(default=None, description="部分扣款金额 (美分)")
    note: Optional[str] = None

class CancelPreviewResponse(SQLModel):
    can_cancel: bool
    is_consumer: bool
    penalty_cents: int
    penalty_amount: float
    currency: str = "usd"
    rule_code: str
    message: str

class OrderWithDetails(SQLModel):
    id: int
    consumer: UserInfo
    provider: UserInfo
    task_id: Optional[int] = None
    supply_id: Optional[int] = None
    amount: float
    currency: str = "usd"
    amount_cents: int = 0
    captured_amount_cents: int = 0
    platform_fee_cents: int = 0
    provider_payout_cents: int = 0
    status: str
    payment_status: str = "unpaid"
    transfer_status: str = "none"
    live_duration_seconds: int = 0
    settlement_due_at: Optional[datetime] = None
    dispute_reason: Optional[str] = None
    created_at: datetime
    start_time: Optional[datetime] = None

class UserRegister(SQLModel):
    username: str = Field(..., description="用户名")
    email: str = Field(..., description="邮箱")
    password: str = Field(..., description="密码")

class SocialLoginRequest(SQLModel):
    provider: str
    token: str

class CancelRequest(SQLModel):
    id: int
    type: str = Field(..., description="类型: task, supply, order")

# --- API 路由 ---

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

async def get_current_user(token: str = Depends(oauth2_scheme), session: Session = Depends(get_session)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, auth_utils.SECRET_KEY, algorithms=[auth_utils.ALGORITHM])
        # pyrefly: ignore [bad-assignment]
        user_id: str = payload.get("sub")
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    
    user = session.get(User, user_id)
    if user is None:
        raise credentials_exception
    return user

def _log_payment_event(
    session: Session,
    action: str,
    status_str: str = "succeeded",
    order_id: Optional[int] = None,
    user_id: Optional[str] = None,
    amount_cents: int = 0,
    currency: str = ps.STRIPE_CURRENCY,
    stripe_object_id: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    detail: Optional[str] = None,
) -> None:
    session.add(PaymentLog(
        order_id=order_id,
        user_id=user_id,
        action=action,
        amount_cents=amount_cents,
        currency=currency,
        stripe_object_id=stripe_object_id,
        idempotency_key=idempotency_key,
        status=status_str,
        detail=detail,
    ))


def _refresh_connect_onboarded_if_needed(user: User, session: Session) -> bool:
    if user.stripe_connect_onboarded:
        return True
    if not user.stripe_connect_id:
        return False
    if not ps.IS_STRIPE_CONFIGURED:
        return user.stripe_connect_onboarded
    if ps.is_connect_account_onboarded_v2(user.stripe_connect_id):
        user.stripe_connect_onboarded = True
        session.add(user)
        session.commit()
    return user.stripe_connect_onboarded


def _ensure_user_has_payment_method(user: User, session: Session) -> bool:
    if user.default_payment_method_id:
        return True
    if user.stripe_customer_id:
        try:
            synced = ps.sync_user_default_payment_method(user, session)
            return bool(synced.get("has_payment_method"))
        except Exception as e:
            print(f"Notice syncing default payment method: {e}")
    return False


def _get_order_time_window(order: Order, session: Session):
    if order.task_id:
        task = session.get(Task, order.task_id)
        if task:
            return task.valid_from, task.valid_to
    if order.supply_id:
        supply = session.get(Supply, order.supply_id)
        if supply:
            return supply.valid_from, supply.valid_to
    return None, None


def _get_order_amount_cents(order: Order) -> int:
    if order.amount_cents and order.amount_cents > 0:
        return order.amount_cents
    return ps.dollars_to_cents(order.amount)


def _transfer_to_provider_for_order(
    session: Session,
    order: Order,
    captured_cents: int,
    charge_id: Optional[str],
    idempotency_prefix: str,
    reason: str,
    operator_id: str,
) -> None:
    fee_cents, payout_cents = ps.calculate_fee_and_payout(captured_cents)
    order.captured_amount_cents = captured_cents
    order.platform_fee_cents = fee_cents
    order.provider_payout_cents = payout_cents
    if charge_id:
        order.stripe_charge_id = charge_id

    if payout_cents <= 0:
        order.transfer_status = "none"
        return

    provider = session.get(User, order.provider_id)
    if not provider or not provider.stripe_connect_id:
        order.transfer_status = "pending"
        _log_payment_event(
            session,
            action="transfer",
            status_str="pending",
            order_id=order.id,
            user_id=order.provider_id,
            amount_cents=payout_cents,
            currency=order.currency,
            detail=f"Provider missing connect account ({reason})",
        )
        return

    _refresh_connect_onboarded_if_needed(provider, session)
    if not provider.stripe_connect_onboarded:
        order.transfer_status = "pending"
        _log_payment_event(
            session,
            action="transfer",
            status_str="pending",
            order_id=order.id,
            user_id=order.provider_id,
            amount_cents=payout_cents,
            currency=order.currency,
            detail=f"Provider connect onboarding incomplete ({reason})",
        )
        return

    idem_key = f"{idempotency_prefix}_transfer_order_{order.id}"
    try:
        transfer = ps.create_provider_transfer(
            order_id=order.id or 0,
            amount_cents=payout_cents,
            currency=order.currency,
            destination_connect_id=provider.stripe_connect_id,
            source_transaction=charge_id,
            metadata={
                "order_id": str(order.id),
                "reason": reason,
                "operator_id": operator_id,
            },
            idempotency_key=idem_key,
        )
        order.stripe_transfer_id = transfer.get("id")
        order.transfer_status = "transferred"
        _log_payment_event(
            session,
            action="transfer",
            status_str="succeeded",
            order_id=order.id,
            user_id=order.provider_id,
            amount_cents=payout_cents,
            currency=order.currency,
            stripe_object_id=order.stripe_transfer_id,
            idempotency_key=idem_key,
            detail=f"{reason} (platform_fee_cents={fee_cents})",
        )
    except Exception as e:
        order.transfer_status = "failed"
        _log_payment_event(
            session,
            action="transfer",
            status_str="failed",
            order_id=order.id,
            user_id=order.provider_id,
            amount_cents=payout_cents,
            currency=order.currency,
            idempotency_key=idem_key,
            detail=f"{reason}: {str(e)}",
        )


def _settle_order_capture_and_transfer(
    session: Session,
    order: Order,
    operator_id: str,
    reason: str = "settlement",
    capture_amount_cents: Optional[int] = None,
) -> None:
    """执行 Capture（全额或部分）+ 扣除 5% 平台抽佣后向供给者 Transfer"""
    target_cents = capture_amount_cents if capture_amount_cents is not None else _get_order_amount_cents(order)
    prev_status = order.status
    charge_id = order.stripe_charge_id
    actual_captured = order.captured_amount_cents

    if target_cents > 0 and order.stripe_payment_intent_id and order.payment_status == "authorized":
        idem_key = f"{reason}_capture_order_{order.id}"
        res = ps.capture_payment_intent(
            payment_intent_id=order.stripe_payment_intent_id,
            amount_to_capture=target_cents if capture_amount_cents is not None else None,
            idempotency_key=idem_key,
        )
        charge_id = res.get("latest_charge") or charge_id
        actual_captured = int(res.get("amount_received") or target_cents)
        order.payment_status = "partially_captured" if (capture_amount_cents is not None and actual_captured < _get_order_amount_cents(order)) else "captured"
        _log_payment_event(
            session,
            action="partial_capture" if order.payment_status == "partially_captured" else "capture",
            status_str="succeeded",
            order_id=order.id,
            user_id=operator_id,
            amount_cents=actual_captured,
            currency=order.currency,
            stripe_object_id=order.stripe_payment_intent_id,
            idempotency_key=idem_key,
            detail=reason,
        )
    elif order.payment_status == "pending_auth" and target_cents > 0:
        consumer = session.get(User, order.consumer_id)
        if consumer and consumer.stripe_customer_id and consumer.default_payment_method_id:
            idem_key = f"{reason}_charge_order_{order.id}"
            res = ps.charge_off_session_immediate(
                order_id=order.id or 0,
                amount_cents=target_cents,
                currency=order.currency,
                customer_id=consumer.stripe_customer_id,
                payment_method_id=consumer.default_payment_method_id,
                metadata={"order_id": str(order.id), "reason": reason},
                idempotency_key=idem_key,
            )
            order.stripe_payment_intent_id = res.get("id")
            charge_id = res.get("latest_charge")
            actual_captured = int(res.get("amount_received") or target_cents)
            order.payment_status = "captured"
            _log_payment_event(
                session,
                action="capture",
                status_str="succeeded",
                order_id=order.id,
                user_id=operator_id,
                amount_cents=actual_captured,
                currency=order.currency,
                stripe_object_id=order.stripe_payment_intent_id,
                idempotency_key=idem_key,
                detail=f"{reason} (from pending_auth)",
            )
    elif order.payment_status in ["captured", "partially_captured"]:
        actual_captured = order.captured_amount_cents or target_cents

    if actual_captured > 0 and order.transfer_status != "transferred":
        _transfer_to_provider_for_order(
            session=session,
            order=order,
            captured_cents=actual_captured,
            charge_id=charge_id,
            idempotency_prefix=reason,
            reason=reason,
            operator_id=operator_id,
        )

    order.status = "paid"
    order.settlement_due_at = None
    session.add(order)
    session.add(OrderLog(
        order_id=order.id,
        operator_id=operator_id,
        action=reason,
        previous_status=prev_status,
        new_status="paid",
    ))


def _release_order_authorization(
    session: Session,
    order: Order,
    operator_id: str,
    reason: str,
) -> None:
    """全额取消预授权释放冻结 (零手续费)"""
    if order.stripe_payment_intent_id and order.payment_status in ["authorized", "pending_payment"]:
        idem_key = f"{reason}_cancel_pi_order_{order.id}"
        try:
            ps.cancel_payment_intent(order.stripe_payment_intent_id, idempotency_key=idem_key)
            _log_payment_event(
                session,
                action="cancel_auth",
                status_str="succeeded",
                order_id=order.id,
                user_id=operator_id,
                amount_cents=_get_order_amount_cents(order),
                currency=order.currency,
                stripe_object_id=order.stripe_payment_intent_id,
                idempotency_key=idem_key,
                detail=reason,
            )
        except Exception as e:
            _log_payment_event(
                session,
                action="cancel_auth",
                status_str="failed",
                order_id=order.id,
                user_id=operator_id,
                amount_cents=_get_order_amount_cents(order),
                currency=order.currency,
                stripe_object_id=order.stripe_payment_intent_id,
                idempotency_key=idem_key,
                detail=f"{reason}: {str(e)}",
            )
    order.payment_status = "canceled"
    order.transfer_status = "none"


def _apply_order_cancel_payment(
    session: Session,
    order: Order,
    operator_id: str,
) -> dict:
    """
    订单取消资金处理:
    - 供给者取消: 不扣消费者费用，全额释放预授权，记录供给者爽约日志
    - 消费者取消: 正常扣 $0.50，临开播 <= 30 分钟 (且超过 2 分钟防误触) 扣 30% (最低 $0.50)，赔付给供给者 (扣平台抽佣 5%)
    """
    is_consumer = operator_id == order.consumer_id
    if not is_consumer:
        _release_order_authorization(session, order, operator_id=operator_id, reason="provider_cancel")
        session.add(OrderLog(
            order_id=order.id,
            operator_id=operator_id,
            action="provider_cancel_no_show",
            previous_status=order.status,
            new_status="canceled",
        ))
        return {"penalty_cents": 0, "rule_code": "provider_cancel_free_to_consumer"}

    start_time, _ = _get_order_time_window(order, session)
    amount_cents = _get_order_amount_cents(order)
    penalty_cents, rule_code = ps.calculate_consumer_cancel_penalty_cents(
        amount_cents=amount_cents,
        order_created_at=order.created_at,
        start_time=start_time,
    )

    if penalty_cents <= 0:
        _release_order_authorization(session, order, operator_id=operator_id, reason="consumer_cancel_zero")
        return {"penalty_cents": 0, "rule_code": rule_code}

    charge_id = None
    actual_captured = 0

    if order.stripe_payment_intent_id and order.payment_status == "authorized":
        idem_key = f"cancel_penalty_capture_order_{order.id}"
        res = ps.capture_payment_intent(
            payment_intent_id=order.stripe_payment_intent_id,
            amount_to_capture=penalty_cents,
            idempotency_key=idem_key,
        )
        charge_id = res.get("latest_charge")
        actual_captured = int(res.get("amount_received") or penalty_cents)
        order.payment_status = "partially_captured" if actual_captured < amount_cents else "captured"
        _log_payment_event(
            session,
            action="partial_capture",
            status_str="succeeded",
            order_id=order.id,
            user_id=operator_id,
            amount_cents=actual_captured,
            currency=order.currency,
            stripe_object_id=order.stripe_payment_intent_id,
            idempotency_key=idem_key,
            detail=f"consumer_cancel:{rule_code}",
        )
    elif order.payment_status == "pending_auth":
        consumer = session.get(User, order.consumer_id)
        if consumer and consumer.stripe_customer_id and consumer.default_payment_method_id:
            idem_key = f"cancel_penalty_offsession_order_{order.id}"
            try:
                res = ps.charge_off_session_immediate(
                    order_id=order.id or 0,
                    amount_cents=penalty_cents,
                    currency=order.currency,
                    customer_id=consumer.stripe_customer_id,
                    payment_method_id=consumer.default_payment_method_id,
                    metadata={"order_id": str(order.id), "reason": f"cancel_penalty:{rule_code}"},
                    idempotency_key=idem_key,
                )
                order.stripe_payment_intent_id = res.get("id")
                charge_id = res.get("latest_charge")
                actual_captured = int(res.get("amount_received") or penalty_cents)
                order.payment_status = "partially_captured" if actual_captured < amount_cents else "captured"
                _log_payment_event(
                    session,
                    action="partial_capture",
                    status_str="succeeded",
                    order_id=order.id,
                    user_id=operator_id,
                    amount_cents=actual_captured,
                    currency=order.currency,
                    stripe_object_id=order.stripe_payment_intent_id,
                    idempotency_key=idem_key,
                    detail=f"consumer_cancel_deferred:{rule_code}",
                )
            except Exception as e:
                order.payment_status = "failed"
                _log_payment_event(
                    session,
                    action="partial_capture",
                    status_str="failed",
                    order_id=order.id,
                    user_id=operator_id,
                    amount_cents=penalty_cents,
                    currency=order.currency,
                    idempotency_key=idem_key,
                    detail=f"consumer_cancel_deferred_failed: {str(e)}",
                )
        else:
            order.payment_status = "canceled"
    else:
        _release_order_authorization(session, order, operator_id=operator_id, reason="consumer_cancel_unauth")

    if actual_captured > 0:
        _transfer_to_provider_for_order(
            session=session,
            order=order,
            captured_cents=actual_captured,
            charge_id=charge_id,
            idempotency_prefix="cancel_penalty",
            reason=f"cancel_penalty:{rule_code}",
            operator_id=operator_id,
        )

    return {"penalty_cents": actual_captured, "rule_code": rule_code}


def run_payment_housekeeping() -> None:
    """
    后台定时巡检任务 (每 60 秒执行一次):
    1. 清理超时的 pending_payment 锁单 (> 5 分钟)，释放 Supply 回池子
    2. 远期单 (pending_auth) 在开播前 24 小时自动发起 off_session 预授权
    3. 过期未达标订单 (matched / live_end 且过 valid_to) 自动 timeout 并释放预授权
    4. 24 小时冷静期到期的 pending_settlement 订单自动 Capture + Transfer -> paid
    """
    now = datetime.utcnow()
    with Session(engine) as session:
        # 1. 清理超过 5 分钟未完成 PaymentSheet 授权的锁单
        stale_cutoff = now - timedelta(minutes=ps.PENDING_BOOKING_TIMEOUT_MINUTES)
        stale_orders = session.exec(
            select(Order).where(
                Order.status == "pending_payment",
                Order.created_at < stale_cutoff,
            )
        ).all()
        for ord_item in stale_orders:
            _release_order_authorization(session, ord_item, operator_id="system", reason="pending_payment_timeout")
            ord_item.status = "canceled"
            session.add(ord_item)
            if ord_item.supply_id:
                sup = session.get(Supply, ord_item.supply_id)
                if sup and sup.status == "pending_payment":
                    sup.status = "created"
                    session.add(sup)
            session.add(OrderLog(order_id=ord_item.id, operator_id="system", action="pending_payment_timeout", previous_status="pending_payment", new_status="canceled"))
        if stale_orders:
            session.commit()

        # 2. 远期预约单 (pending_auth) 开播前 24 小时自动预授权
        pending_auth_orders = session.exec(
            select(Order).where(
                Order.status == "matched",
                Order.payment_status == "pending_auth",
            )
        ).all()
        for ord_item in pending_auth_orders:
            start_time, _ = _get_order_time_window(ord_item, session)
            if start_time and (start_time - now) <= timedelta(hours=ps.DEFERRED_AUTH_HOURS_BEFORE):
                consumer = session.get(User, ord_item.consumer_id)
                amount_cents = _get_order_amount_cents(ord_item)
                if consumer and consumer.stripe_customer_id and consumer.default_payment_method_id:
                    idem_key = f"deferred_auth_order_{ord_item.id}"
                    try:
                        pi = ps.create_off_session_hold(
                            order_id=ord_item.id or 0,
                            amount_cents=amount_cents,
                            currency=ord_item.currency,
                            customer_id=consumer.stripe_customer_id,
                            payment_method_id=consumer.default_payment_method_id,
                            metadata={"order_id": str(ord_item.id), "deferred_auth": "true"},
                            idempotency_key=idem_key,
                        )
                        if pi.get("status") == "requires_capture":
                            ord_item.stripe_payment_intent_id = pi["id"]
                            ord_item.payment_status = "authorized"
                            session.add(ord_item)
                            _log_payment_event(
                                session,
                                action="authorize",
                                status_str="succeeded",
                                order_id=ord_item.id,
                                user_id=consumer.id,
                                amount_cents=amount_cents,
                                currency=ord_item.currency,
                                stripe_object_id=pi["id"],
                                idempotency_key=idem_key,
                                detail="deferred_auth_24h",
                            )
                        else:
                            raise RuntimeError(f"Unexpected PaymentIntent status: {pi.get('status')}")
                    except Exception as e:
                        ord_item.payment_status = "failed"
                        ord_item.status = "canceled"
                        session.add(ord_item)
                        if ord_item.task_id:
                            t = session.get(Task, ord_item.task_id)
                            if t and t.status == "matched":
                                t.status = "canceled"
                                session.add(t)
                        if ord_item.supply_id:
                            s = session.get(Supply, ord_item.supply_id)
                            if s and s.status == "matched":
                                s.status = "created"
                                session.add(s)
                        session.add(OrderLog(order_id=ord_item.id, operator_id="system", action="deferred_auth_failed", previous_status="matched", new_status="canceled"))
                        _log_payment_event(
                            session,
                            action="authorize",
                            status_str="failed",
                            order_id=ord_item.id,
                            user_id=ord_item.consumer_id,
                            amount_cents=amount_cents,
                            currency=ord_item.currency,
                            idempotency_key=idem_key,
                            detail=f"deferred_auth_failed: {str(e)}",
                        )
        if pending_auth_orders:
            session.commit()

        # 3. 过期未开播或未达最低通话时长的订单自动 timeout 并释放冻结
        candidate_timeouts = session.exec(
            select(Order).where(col(Order.status).in_(["matched", "live_end"]))
        ).all()
        timeout_changed = False
        for ord_item in candidate_timeouts:
            _, valid_to = _get_order_time_window(ord_item, session)
            if valid_to and valid_to < now:
                prev = ord_item.status
                _release_order_authorization(session, ord_item, operator_id="system", reason="order_timeout")
                ord_item.status = "timeout"
                session.add(ord_item)
                session.add(OrderLog(order_id=ord_item.id, operator_id="system", action="timeout", previous_status=prev, new_status="timeout"))
                timeout_changed = True
        if timeout_changed:
            session.commit()

        # 4. 24 小时冷静期到期的订单自动 Capture + Transfer -> paid
        due_orders = session.exec(
            select(Order).where(
                Order.status == "pending_settlement",
                col(Order.settlement_due_at).is_not(None),
                col(Order.settlement_due_at) <= now,
            )
        ).all()
        for ord_item in due_orders:
            try:
                _settle_order_capture_and_transfer(
                    session=session,
                    order=ord_item,
                    operator_id="system_auto_settle",
                    reason="auto_settle_24h",
                )
                session.commit()
            except Exception as e:
                session.rollback()
                print(f"[Housekeeping] Auto-settle failed for order {ord_item.id}: {e}")


async def _housekeeping_loop():
    while True:
        try:
            await asyncio.to_thread(run_payment_housekeeping)
        except Exception as e:
            print(f"[Housekeeping] Error in background loop: {e}")
        await asyncio.sleep(60)


@app.on_event("startup")
async def on_startup():
    global _housekeeping_task
    create_db_and_tables()
    _housekeeping_task = asyncio.create_task(_housekeeping_loop())


@app.on_event("shutdown")
async def on_shutdown():
    global _housekeeping_task
    if _housekeeping_task:
        _housekeeping_task.cancel()
        _housekeeping_task = None

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """计算两点间的哈弗辛距离 (km)"""
    R = 6371  # 地球半径 (km)
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

@app.get("/")
async def root():
    return {"status": "ok", "message": "VisionUber API is running"}

@app.get("/feed", response_model=List[Union[SupplyRead, TaskRead]])
async def get_feed(
    is_consumer: bool = Query(True, description="角色标识: True 为消费者(看供给), False 为供给者(看需求)"),
    user_lat: Optional[float] = Query(None, description="用户当前纬度"),
    user_lng: Optional[float] = Query(None, description="用户当前经度"),
    session: Session = Depends(get_session)
):
    """
    根据角色返回信息流:
    - 消费者 (is_consumer=True): 看到的是周围的 [供给/服务]
    - 供给者 (is_consumer=False): 看到的是周围的 [任务/需求]
    """
    now = datetime.utcnow()

    if is_consumer:
        # 消费者看“谁能帮我看”
        # pyrefly: ignore [bad-argument-type]
        results = session.exec(select(Supply, User.nickname, User.avatar).join(User, Supply.user_id == User.id).where(Supply.status == "created").where(Supply.valid_to > now)).all()
        items = []
        for supply, nickname, avatar in results:
            item = SupplyRead.model_validate(supply)
            item.nickname = nickname
            item.avatar = avatar
            if user_lat is not None and user_lng is not None:
                item.distance_km = round(haversine_distance(user_lat, user_lng, supply.lat, supply.lng), 2)
            items.append(item)
            
        if user_lat is not None and user_lng is not None:
            items = sorted(items, key=lambda x: x.distance_km if x.distance_km is not None else float('inf'))
    else:
        # 供给者看“谁想看什么”
        # pyrefly: ignore [bad-argument-type]
        results = session.exec(select(Task, User.nickname, User.avatar).join(User, Task.user_id == User.id).where(Task.status == "created").where(Task.valid_to > now)).all()
        items = []
        for task, nickname, avatar in results:
            item = TaskRead.model_validate(task)
            item.nickname = nickname
            item.avatar = avatar
            if user_lat is not None and user_lng is not None:
                item.distance_km = round(haversine_distance(user_lat, user_lng, task.lat, task.lng), 2)
            items.append(item)
            
        if user_lat is not None and user_lng is not None:
            items = sorted(items, key=lambda x: x.distance_km if x.distance_km is not None else float('inf'))
        
    return items

@app.post("/create")
async def create_entry(
    item_data: str = Form(..., description="The Task/Supply data as a JSON string"),
    cover_file: Optional[UploadFile] = File(None, description="Optional cover image for the task/supply"),
    is_consumer: bool = Query(True, description="角色标识: True 为消费者(发布需求), False 为供给者(发布服务)"),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    创建发布: - 消费者 (is_consumer=True): 发布需求 - 供给者 (is_consumer=False): 发布服务
    """
    try:
        item = json.loads(item_data)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON format for item_data.")

    # Handle file upload
    if cover_file:
        # pyrefly: ignore [missing-attribute]
        if not cover_file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Only images are allowed for cover.")
        
        # pyrefly: ignore [missing-attribute, not-iterable]
        file_extension = cover_file.filename.split(".")[-1] if "." in cover_file.filename else "jpg"
        entity_type = "tasks" if is_consumer else "supplies"
        file_path = f"{entity_type}/{current_user.id}/cover_{int(time.time())}.{file_extension}"

        content = await cover_file.read()
        # pyrefly: ignore [bad-argument-type]
        cover_image_url = await gcs_service.upload_file(content, file_path, cover_file.content_type)
        
        item["cover_image_url"] = cover_image_url

    # 移除客户端传入的临时 ID，统一由数据库自增分配
    item.pop("id", None)

    # 强制使用当前登录用户的 ID，防止伪造
    item["user_id"] = current_user.id

    # 强制设置状态为 created，忽略前端传入的状态
    item["status"] = "created"

    if is_consumer:
        # 消费者发布需求前必须已绑定有效支付卡 (方案 2A)
        if not _ensure_user_has_payment_method(current_user, session):
            raise HTTPException(
                status_code=402,
                detail="PAYMENT_METHOD_REQUIRED: 发布需求前请先绑定支付卡",
            )
        try:
            budget_val = float(item.get("budget", 0))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="无效的预算金额")
        if ps.dollars_to_cents(budget_val) < ps.MIN_ORDER_AMOUNT_CENTS:
            raise HTTPException(status_code=400, detail="需求预算最低为 $1.00 USD")

        try:
            task_item = Task.model_validate(item) 
            session.add(task_item)
            session.commit()
            session.refresh(task_item)
            session.add(TaskLog(task_id=task_item.id, operator_id=current_user.id, action="create", previous_status=None, new_status="created"))
            session.commit()
            return {"status": "success", "task_id": task_item.id}
        except ValidationError as e: 
            raise HTTPException(status_code=400, detail=f"数据格式错误 (期望 Task): {e}")
    else:
        # 供给者发布供给前必须先完成 Stripe Connect 收款认证
        if not _refresh_connect_onboarded_if_needed(current_user, session):
            raise HTTPException(
                status_code=402,
                detail="STRIPE_CONNECT_REQUIRED: 发布供给前请先完成 Stripe Connect 收款账户设置",
            )
        try:
            price_val = float(item.get("price", 0))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="无效的服务价格")
        if ps.dollars_to_cents(price_val) < ps.MIN_ORDER_AMOUNT_CENTS:
            raise HTTPException(status_code=400, detail="服务价格最低为 $1.00 USD")

        try:
            supply_item = Supply.model_validate(item) 
            session.add(supply_item)
            session.commit()
            session.refresh(supply_item)
            session.add(SupplyLog(supply_id=supply_item.id, operator_id=current_user.id, action="create", previous_status=None, new_status="created"))
            session.commit()
            return {"status": "success", "supply_id": supply_item.id}
        except ValidationError as e:
            raise HTTPException(status_code=400, detail=f"数据格式错误 (期望 Supply): {e}") 

@app.post("/cancel")
async def cancel_entry(
    req: CancelRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    取消发布的任务、供给或订单
    """
    if req.type not in ["task", "supply", "order"]:
        raise HTTPException(status_code=400, detail="Invalid type. Must be 'task', 'supply' or 'order'")

    if req.type == "order":
        order = session.get(Order, req.id)
        if not order:
            raise HTTPException(status_code=404, detail="Order not found")
        
        if current_user.id not in [order.consumer_id, order.provider_id]:
            raise HTTPException(status_code=403, detail="Permission denied")

        if order.status != "matched":
             raise HTTPException(status_code=400, detail="Only matched orders can be canceled")

        item = None
        is_publisher = False
        
        if order.task_id:
            item = session.get(Task, order.task_id)
            if item and item.user_id == current_user.id:
                is_publisher = True
        elif order.supply_id:
            item = session.get(Supply, order.supply_id)
            if item and item.user_id == current_user.id:
                is_publisher = True
        
        previous_order_status = order.status
        # 先执行资金取消/违约金扣款与供给者赔付逻辑
        penalty_result = _apply_order_cancel_payment(session, order, operator_id=current_user.id)

        # 1. 发布者取消 -> 逻辑同取消 Task/Supply (双向取消)
        if is_publisher:
            order.status = "canceled"
            session.add(order)
            session.add(OrderLog(order_id=order.id, operator_id=current_user.id, action="cancel", previous_status=previous_order_status, new_status="canceled"))
            if item:
                prev_item_status = item.status
                item.status = "canceled"
                session.add(item)
                if isinstance(item, Task):
                    session.add(TaskLog(task_id=item.id, operator_id=current_user.id, action="cancel_by_order", previous_status=prev_item_status, new_status="canceled"))
                elif isinstance(item, Supply):
                    session.add(SupplyLog(supply_id=item.id, operator_id=current_user.id, action="cancel_by_order", previous_status=prev_item_status, new_status="canceled"))
        # 2. 接单者/下单者取消 -> 订单取消，Task/Supply 回归池子
        else:
            order.status = "canceled"
            session.add(order)
            session.add(OrderLog(order_id=order.id, operator_id=current_user.id, action="cancel", previous_status=previous_order_status, new_status="canceled"))
            if item:
                prev_item_status = item.status
                item.status = "created"
                session.add(item)
                if isinstance(item, Task):
                    session.add(TaskLog(task_id=item.id, operator_id=current_user.id, action="revert_by_order_cancel", previous_status=prev_item_status, new_status="created"))
                elif isinstance(item, Supply):
                    session.add(SupplyLog(supply_id=item.id, operator_id=current_user.id, action="revert_by_order_cancel", previous_status=prev_item_status, new_status="created"))
        
        session.commit()
        return {
            "status": "success",
            "message": "Order canceled",
            "penalty_cents": penalty_result["penalty_cents"],
            "penalty_amount": ps.cents_to_dollars(penalty_result["penalty_cents"]),
            "rule_code": penalty_result["rule_code"],
        }

    item = None
    if req.type == "task":
        item = session.get(Task, req.id)
    else:
        item = session.get(Supply, req.id)

    if not item:
        raise HTTPException(status_code=404, detail=f"{req.type} not found")

    # 1. 校验是否是用户发布的
    if item.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Permission denied")

    # 2. 校验状态
    if item.status not in ["created", "matched"]:
        raise HTTPException(status_code=400, detail="Only created or matched items can be canceled")

    # 3. 修改状态
    previous_status = item.status
    item.status = "canceled"
    session.add(item)
    
    if req.type == "task":
        session.add(TaskLog(task_id=item.id, operator_id=current_user.id, action="cancel", previous_status=previous_status, new_status="canceled"))
    else:
        session.add(SupplyLog(supply_id=item.id, operator_id=current_user.id, action="cancel", previous_status=previous_status, new_status="canceled"))

    if previous_status == "matched":
        # 找到关联的订单也取消
        if req.type == "task":
            order = session.exec(select(Order).where(Order.task_id == item.id).where(Order.status != "canceled")).first()
        else:
            order = session.exec(select(Order).where(Order.supply_id == item.id).where(Order.status != "canceled")).first()
        
        if order:
            prev_ord_status = order.status
            _apply_order_cancel_payment(session, order, operator_id=current_user.id)
            order.status = "canceled"
            session.add(order)
            session.add(OrderLog(order_id=order.id, operator_id=current_user.id, action="cancel_by_item", previous_status=prev_ord_status, new_status="canceled"))

    session.commit()
    return {"status": "success", "message": f"{req.type} canceled"}

@app.get("/task/{task_id}", response_model=TaskRead)
async def get_task_detail(
    task_id: int,
    user_lat: Optional[float] = Query(None, description="用户当前纬度"),
    user_lng: Optional[float] = Query(None, description="用户当前经度"),
    session: Session = Depends(get_session)
):
    """
    获取单个任务详情
    """
    # pyrefly: ignore [bad-argument-type]
    result = session.exec(select(Task, User.nickname, User.avatar).join(User, Task.user_id == User.id).where(Task.id == task_id)).first()
    if not result:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task, nickname, avatar = result
    item = TaskRead.model_validate(task)
    item.nickname = nickname
    item.avatar = avatar
    if user_lat is not None and user_lng is not None:
        item.distance_km = round(haversine_distance(user_lat, user_lng, task.lat, task.lng), 2)
    return item

@app.get("/supply/{supply_id}", response_model=SupplyRead)
async def get_supply_detail(
    supply_id: int,
    user_lat: Optional[float] = Query(None, description="用户当前纬度"),
    user_lng: Optional[float] = Query(None, description="用户当前经度"),
    session: Session = Depends(get_session)
):
    """
    获取单个供给详情
    """
    # pyrefly: ignore [bad-argument-type]
    result = session.exec(select(Supply, User.nickname, User.avatar).join(User, Supply.user_id == User.id).where(Supply.id == supply_id)).first()
    if not result:
        raise HTTPException(status_code=404, detail="Supply not found")
    
    supply, nickname, avatar = result
    item = SupplyRead.model_validate(supply)
    item.nickname = nickname
    item.avatar = avatar
    if user_lat is not None and user_lng is not None:
        item.distance_km = round(haversine_distance(user_lat, user_lng, supply.lat, supply.lng), 2)
    return item

@app.get("/search")
async def search(
    q: str,
    is_consumer: bool = Query(True, description="角色标识: True 为消费者(搜供给), False 为供给者(搜需求)"),
    user_lat: Optional[float] = Query(None, description="用户当前纬度"),
    user_lng: Optional[float] = Query(None, description="用户当前经度"),
    session: Session = Depends(get_session)
):
    """
    搜索功能:
    - 消费者 (is_consumer=True): 搜索供给库
    - 供给者 (is_consumer=False): 搜索任务库
    """
    now = datetime.utcnow()

    if is_consumer:
        # pyrefly: ignore [bad-argument-type, missing-attribute]
        db_results = session.exec(select(Supply, User.nickname, User.avatar).join(User, Supply.user_id == User.id).where(Supply.title.contains(q)).where(Supply.status == "created").where(Supply.valid_to > now).order_by(Supply.rating.desc())).all()
        results = []
        for supply, nickname, avatar in db_results:
            item = SupplyRead.model_validate(supply)
            item.nickname = nickname
            item.avatar = avatar
            if user_lat is not None and user_lng is not None:
                item.distance_km = round(haversine_distance(user_lat, user_lng, supply.lat, supply.lng), 2)
            results.append(item)
        target = "supply"
        if user_lat is not None and user_lng is not None:
            results = sorted(results, key=lambda x: x.distance_km if x.distance_km is not None else float('inf'))
    else:
        # pyrefly: ignore [bad-argument-type, missing-attribute]
        db_results = session.exec(select(Task, User.nickname, User.avatar).join(User, Task.user_id == User.id).where(Task.title.contains(q)).where(Task.status == "created").where(Task.valid_to > now)).all()
        results = []
        for task, nickname, avatar in db_results:
            item = TaskRead.model_validate(task)
            item.nickname = nickname
            item.avatar = avatar
            if user_lat is not None and user_lng is not None:
                item.distance_km = round(haversine_distance(user_lat, user_lng, task.lat, task.lng), 2)
            results.append(item)
        target = "task"
        if user_lat is not None and user_lng is not None:
            results = sorted(results, key=lambda x: x.distance_km if x.distance_km is not None else float('inf'))

    return {"query": q, "target": target, "results": results}

@app.get("/history/task", response_model=List[Task])
async def get_task_history(
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    获取当前用户的发布需求(Task)历史
    状态逻辑: 优先读取关联 Order 的状态 (如 live_end, paied)，若无 Order 则使用 Task 自身状态
    """
    # 关联查询 Task 和 Order 的状态
    # 过滤掉已取消的订单，只关注有效流转中的订单状态
    statement = (
        select(Task, Order.status)
        # pyrefly: ignore [bad-argument-type]
        .outerjoin(Order, (col(Order.task_id) == col(Task.id)) & (~col(Order.status).in_(["canceled", "pending_payment"])))
        .where(Task.user_id == current_user.id)
        # pyrefly: ignore [missing-attribute]
        .order_by(Task.created_at.desc())
    )
    results = session.exec(statement).all()
    
    tasks = []
    now = datetime.utcnow()
    for task, order_status in results:
        # 1. 如果存在关联订单，订单状态即为任务的最新状态 (覆盖 matched)
        if order_status:
            task.status = order_status
        
        # 2. 如果没有订单 (处于 created 状态)，检查是否超时
        if task.status in ["created", "matched"] and task.valid_to < now:
            task.status = "timeout" # 仅修改内存对象，不写入数据库
        
        tasks.append(task)
        
    return tasks

@app.get("/history/supply", response_model=List[Supply])
async def get_supply_history(
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    
    """
    获取当前用户的发布服务(Supply)历史
    状态逻辑: 优先读取关联 Order 的状态
    """
    statement = (
        select(Supply, Order.status)
        # pyrefly: ignore [bad-argument-type]
        .outerjoin(Order, (col(Order.supply_id) == col(Supply.id)) & (~col(Order.status).in_(["canceled", "pending_payment"])))
        .where(Supply.user_id == current_user.id)
        # pyrefly: ignore [missing-attribute]
        .order_by(Supply.created_at.desc())
    )
    results = session.exec(statement).all()
    
    supplies = []
    now = datetime.utcnow()
    for supply, order_status in results:
        if order_status:
            supply.status = order_status
            
        if supply.status in ["created", "matched"] and supply.valid_to < now:
            supply.status = "timeout"
        supplies.append(supply)
        
    return supplies

def verify_google_token(token: str) -> dict:
    """
    验证 Google ID Token。
    生产环境建议使用 google-auth 库，这里使用标准 HTTP 请求以减少依赖。
    """
    url = f"https://oauth2.googleapis.com/tokeninfo?id_token={token}"
    try:
        with urllib.request.urlopen(url) as response:
            if response.status != 200:
                raise HTTPException(status_code=400, detail="Invalid Google token")
            data = json.loads(response.read().decode())
            if "sub" not in data:
                 raise HTTPException(status_code=400, detail="Invalid Google token payload")
            return data
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Token verification failed: {str(e)}")

def verify_facebook_token(token: str) -> dict:
    """
    验证 Facebook Access Token
    """
    url = f"https://graph.facebook.com/me?access_token={token}&fields=id,name,email,picture"
    try:
        with urllib.request.urlopen(url) as response:
            if response.status != 200:
                raise HTTPException(status_code=400, detail="Invalid Facebook token")
            data = json.loads(response.read().decode())
            
            # 映射 Facebook 字段到系统标准字段
            return {
                "sub": data["id"],
                "email": data.get("email"),
                "name": data.get("name"),
                "picture": data.get("picture", {}).get("data", {}).get("url")
            }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Facebook verification failed: {str(e)}")

def verify_apple_token(token: str) -> dict:
    """
    验证 Apple ID Token (JWT)
    """
    keys_url = "https://appleid.apple.com/auth/keys"
    try:
        # 1. 获取 Token Header 中的 kid
        header = jwt.get_unverified_header(token)
        kid = header.get("kid")
        
        # 2. 获取 Apple 公钥集
        with urllib.request.urlopen(keys_url) as response:
            jwks = json.loads(response.read().decode())
            
        # 3. 验证并解码
        # 注意：生产环境应验证 aud (client_id)，这里为通用性暂时跳过 aud 验证
        payload = jwt.decode(
            token,
            jwks,
            algorithms=["RS256"],
            options={"verify_aud": False} 
        )
        
        return {
            "sub": payload["sub"],
            "email": payload.get("email"),
            "name": payload.get("name"), # Apple Token 仅在首次授权时包含 name
            "picture": None
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Apple verification failed: {str(e)}")

@app.post("/auth/social-login")
async def social_login(
    req: SocialLoginRequest,
    session: Session = Depends(get_session)
):
    if req.provider not in ["google", "facebook", "apple"]:
        raise HTTPException(status_code=400, detail=f"Provider '{req.provider}' is not supported")

    # 1. 验证身份 (分发到对应的验证函数)
    if req.provider == "google":
        ext_user_info = verify_google_token(req.token)
    elif req.provider == "facebook":
        ext_user_info = verify_facebook_token(req.token)
    elif req.provider == "apple":
        ext_user_info = verify_apple_token(req.token)
    
    provider_user_id = ext_user_info["sub"]
    email = ext_user_info.get("email")
    name = ext_user_info.get("name", "")
    picture = ext_user_info.get("picture", None)

    if not email:
        raise HTTPException(status_code=400, detail="Email not found in token")

    # 2. 匹配或创建账号 (影子账号逻辑)
    # A. 查关联表 SocialAccount
    social_acc = session.exec(select(SocialAccount).where(
        SocialAccount.provider == req.provider,
        SocialAccount.provider_user_id == provider_user_id
    )).first()

    user = None
    if social_acc:
        user = session.get(User, social_acc.user_id)
    else:
        # B. 没绑定过，查 User 表看 email 是否存在 (账号合并逻辑)
        user = session.exec(select(User).where(User.email == email)).first()
        if not user:
            # C. 彻底的新用户，创建 User
            # 生成一个随机或基于邮箱的用户名
            base_username = email.split("@")[0]
            new_username = f"{base_username}_{str(uuid.uuid4())[:4]}"
            user = User(username=new_username, email=email, hashed_password=None, avatar=picture, nickname=name)
            session.add(user)
            session.commit()
            session.refresh(user)
        
        # D. 建立关联关系
        new_social = SocialAccount(provider=req.provider, provider_user_id=provider_user_id, user_id=user.id)
        session.add(new_social)
        session.commit()

    # 3. 发放系统 JWT
    # pyrefly: ignore [missing-attribute]
    access_token = auth_utils.create_access_token(data={"sub": user.id})
    # pyrefly: ignore [missing-attribute]
    return {"access_token": access_token, "token_type": "bearer", "user_id": user.id, "username": user.username, "nickname": user.nickname, "email": user.email, "avatar": user.avatar}

@app.post("/token")
async def login_for_access_token(
    form_data: OAuth2PasswordRequestForm = Depends(),
    session: Session = Depends(get_session)
):
    # 1. 查询用户
    user = session.exec(select(User).where(
        (User.username == form_data.username) | (User.email == form_data.username)
    )).first()
    
    # 2. 验证用户是否存在及密码是否正确
    if not user or not user.hashed_password or not auth_utils.verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # 3. 生成 JWT 令牌
    access_token_expires = timedelta(minutes=auth_utils.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = auth_utils.create_access_token(
        data={"sub": user.id}, expires_delta=access_token_expires
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user_id": user.id,
        "username": user.username,
        "nickname": user.nickname,
        "email": user.email,
        "avatar": user.avatar
    }

@app.post("/register")
async def register(
    user_in: UserRegister,
    session: Session = Depends(get_session)
):
    # 1. 检查用户名或邮箱是否已存在
    existing_user = session.exec(select(User).where((User.username == user_in.username) | (User.email == user_in.email))).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Username or email already registered")
    
    # 2. 加密密码并创建用户
    hashed_password = auth_utils.get_password_hash(user_in.password)
    db_user = User(
        username=user_in.username,
        email=user_in.email,
        hashed_password=hashed_password,
        nickname=user_in.username
    )
    session.add(db_user)
    session.commit()
    session.refresh(db_user)
    return {"status": "success", "user_id": db_user.id, "username": db_user.username}

@app.get("/users/me")
async def get_me(current_user: User = Depends(get_current_user)):
    """验证当前登录 Token 并返回基础用户信息"""
    return {
        "id": current_user.id,
        "username": current_user.username,
        "email": current_user.email,
        "nickname": current_user.nickname,
        "avatar": current_user.avatar,
        "has_payment_method": bool(current_user.default_payment_method_id),
        "stripe_connect_onboarded": current_user.stripe_connect_onboarded,
    }

@app.post("/users/me/avatar")
async def update_avatar(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session)
):
    # 1. 验证文件类型
    # pyrefly: ignore [missing-attribute]
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only images are allowed")

    # 2. 生成存储路径 (uid/avatar_timestamp.jpg)
    # pyrefly: ignore [missing-attribute]
    file_extension = file.filename.split(".")[-1]
    file_path = f"avatars/{current_user.id}/avatar_{int(time.time())}.{file_extension}"

    # 3. 读取内容并上传到 GCS
    content = await file.read()
    # pyrefly: ignore [bad-argument-type]
    avatar_url = await gcs_service.upload_file(content, file_path, file.content_type)

    # 4. 更新数据库中的用户头像字段
    current_user.avatar = avatar_url
    session.add(current_user)
    session.commit()

    return {"status": "success", "avatar_url": avatar_url}

@app.get("/users/{user_id}/profile", response_model=UserProfilePublic)
async def get_user_profile(
    user_id: str,
    session: Session = Depends(get_session)
):
    """
    获取可对外的个人页只读信息 (头像、昵称、历史发布供给数量、历史发布需求数量、历史成功的成单数)
    """
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # 1. 历史发布供给数量
    supplies_count = session.exec(
        select(func.count()).select_from(Supply).where(Supply.user_id == user_id)
    ).one()

    # 2. 历史发布需求数量
    tasks_count = session.exec(
        select(func.count()).select_from(Task).where(Task.user_id == user_id)
    ).one()

    # 3. 历史成功的成单数 (状态为 matched, live_start, live_end, paied 等非取消/非超时订单)
    deals_count = session.exec(
        select(func.count())
        .select_from(Order)
        .where(
            (Order.consumer_id == user_id) | (Order.provider_id == user_id)
        )
        .where(col(Order.status).in_(["matched", "live_start", "live_end", "pending_settlement", "paid", "paied"]))
    ).one()

    return UserProfilePublic(
        user_id=user.id,
        username=user.username,
        nickname=user.nickname or user.username,
        avatar=user.avatar,
        history_supplies_count=supplies_count,
        history_tasks_count=tasks_count,
        successful_deals_count=deals_count
    )

# --- 订单系统路由 ---


def _build_order_with_details(
    order: Order,
    consumer: User,
    provider: User,
    task: Optional[Task],
    supply: Optional[Supply],
) -> OrderWithDetails:
    now = datetime.utcnow()
    display_status = order.status
    if display_status == "paied":
        display_status = "paid"
    if display_status == "matched":
        if task and task.valid_to < now:
            display_status = "timeout"
        elif supply and supply.valid_to < now:
            display_status = "timeout"

    start_time = task.valid_from if task else (supply.valid_from if supply else None)
    return OrderWithDetails(
        id=order.id,
        consumer=UserInfo(id=consumer.id, username=consumer.username, nickname=consumer.nickname, avatar=consumer.avatar),
        provider=UserInfo(id=provider.id, username=provider.username, nickname=provider.nickname, avatar=provider.avatar),
        task_id=order.task_id,
        supply_id=order.supply_id,
        amount=order.amount,
        currency=order.currency or ps.STRIPE_CURRENCY,
        amount_cents=_get_order_amount_cents(order),
        captured_amount_cents=order.captured_amount_cents or 0,
        platform_fee_cents=order.platform_fee_cents or 0,
        provider_payout_cents=order.provider_payout_cents or 0,
        status=display_status,
        payment_status=order.payment_status or "unpaid",
        transfer_status=order.transfer_status or "none",
        live_duration_seconds=order.live_duration_seconds or 0,
        settlement_due_at=order.settlement_due_at,
        dispute_reason=order.dispute_reason,
        created_at=order.created_at,
        start_time=start_time,
    )


@app.post("/orders/task/{task_id}/accept")
async def accept_task(
    task_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    供给者接单 (方案 2A):
    1. 对 Task 加行锁防并发抢单
    2. 校验供给者已完成 Stripe Connect Onboarding
    3. 5 天内开播: 后台使用买家已绑定默认卡发起 off_session 预授权冻结 (manual capture)
       超过 5 天开播: 置为 pending_auth，开播前 24h 自动预授权
    """
    # 1. 校验供给者收款认证
    if not _refresh_connect_onboarded_if_needed(current_user, session):
        raise HTTPException(
            status_code=402,
            detail="STRIPE_CONNECT_REQUIRED: 接单前请先完成 Stripe Connect 收款账户设置",
        )

    # 2. 行锁查询 Task，防止并发抢单
    task = session.exec(
        select(Task).where(Task.id == task_id).with_for_update()
    ).first()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if task.user_id == current_user.id:
        raise HTTPException(status_code=400, detail="Cannot accept your own task")
    if task.status != "created":
        raise HTTPException(status_code=400, detail="Task is not available")
    if task.valid_to < datetime.utcnow():
        raise HTTPException(status_code=400, detail="Task has expired")

    amount_cents = ps.dollars_to_cents(task.budget)
    if amount_cents < ps.MIN_ORDER_AMOUNT_CENTS:
        raise HTTPException(status_code=400, detail="Task budget must be at least $1.00 USD")

    # 3. 校验买家已绑定可用支付卡
    consumer = session.get(User, task.user_id)
    if not consumer or not _ensure_user_has_payment_method(consumer, session):
        raise HTTPException(
            status_code=402,
            detail="CONSUMER_NO_PAYMENT_METHOD: 需求发布方尚未绑定有效支付卡，暂时无法接单",
        )

    defer_auth = ps.should_defer_authorization(task.valid_from)
    order = Order(
        consumer_id=task.user_id,
        provider_id=current_user.id,
        task_id=task.id,
        amount=task.budget,
        currency=ps.STRIPE_CURRENCY,
        amount_cents=amount_cents,
        status="matched",
        payment_status="pending_auth" if defer_auth else "unpaid",
    )
    session.add(order)
    session.flush()  # 预先获取 order.id 用于 Stripe 幂等键和 metadata

    if not defer_auth:
        idem_key = f"accept_auth_order_{order.id}"
        try:
            pi = ps.create_off_session_hold(
                order_id=order.id or 0,
                amount_cents=amount_cents,
                currency=ps.STRIPE_CURRENCY,
                customer_id=consumer.stripe_customer_id or "",
                payment_method_id=consumer.default_payment_method_id or "",
                metadata={
                    "order_id": str(order.id),
                    "task_id": str(task.id),
                    "consumer_id": consumer.id,
                    "provider_id": current_user.id,
                },
                idempotency_key=idem_key,
            )
            if pi.get("status") != "requires_capture":
                raise RuntimeError(f"Payment requires action or unexpected status: {pi.get('status')}")
            order.stripe_payment_intent_id = pi["id"]
            order.payment_status = "authorized"
            _log_payment_event(
                session,
                action="authorize",
                status_str="succeeded",
                order_id=order.id,
                user_id=consumer.id,
                amount_cents=amount_cents,
                currency=ps.STRIPE_CURRENCY,
                stripe_object_id=pi["id"],
                idempotency_key=idem_key,
                detail="task_accept_off_session",
            )
        except Exception as e:
            session.rollback()
            # 单独记录失败日志，不污染已回滚事务
            _log_payment_event(
                session,
                action="authorize",
                status_str="failed",
                order_id=None,
                user_id=consumer.id,
                amount_cents=amount_cents,
                currency=ps.STRIPE_CURRENCY,
                idempotency_key=idem_key,
                detail=f"task_{task.id}_accept_failed: {str(e)}",
            )
            session.commit()
            raise HTTPException(
                status_code=402,
                detail=f"PAYMENT_AUTH_FAILED: 买家支付预授权失败（余额不足或银行需要验证），暂时无法接单 ({str(e)})",
            )

    task.status = "matched"
    session.add(order)
    session.add(task)
    session.add(OrderLog(order_id=order.id, operator_id=current_user.id, action="create", previous_status=None, new_status="matched"))
    session.add(TaskLog(task_id=task.id, operator_id=current_user.id, action="match", previous_status="created", new_status="matched"))
    session.commit()
    session.refresh(order)

    return {
        "status": "success",
        "order_id": order.id,
        "payment_status": order.payment_status,
        "message": "Task accepted",
        "start_time": task.valid_from,
    }


@app.post("/orders/supply/{supply_id}/book")
async def book_supply(
    supply_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    消费者预订供给:
    - 对 Supply 加行锁防并发超卖
    - 超过 5 天开播: 校验已绑卡后直接成单 (pending_auth，开播前 24h 自动预授权)
    - 5 天内开播: 创建 5 分钟临时锁单 pending_payment，返回 PaymentIntent(manual) client_secret 给前端拉起 PaymentSheet 冻结
    """
    now = datetime.utcnow()
    supply = session.exec(
        select(Supply).where(Supply.id == supply_id).with_for_update()
    ).first()
    if not supply:
        raise HTTPException(status_code=404, detail="Supply not found")
    if supply.user_id == current_user.id:
        raise HTTPException(status_code=400, detail="Cannot book your own supply")

    # 如果处于超过 5 分钟未支付的僵死锁单，自动释放
    if supply.status == "pending_payment":
        stale_cutoff = now - timedelta(minutes=ps.PENDING_BOOKING_TIMEOUT_MINUTES)
        pending_ord = session.exec(
            select(Order).where(
                Order.supply_id == supply.id,
                Order.status == "pending_payment",
            )
        ).first()
        if pending_ord and (pending_ord.created_at < stale_cutoff or pending_ord.consumer_id == current_user.id):
            _release_order_authorization(session, pending_ord, operator_id=current_user.id, reason="rebook_cleanup")
            pending_ord.status = "canceled"
            session.add(pending_ord)
            supply.status = "created"
            session.add(supply)
            session.flush()

    if supply.status != "created":
        raise HTTPException(status_code=400, detail="Supply is not available")
    if supply.valid_to < now:
        raise HTTPException(status_code=400, detail="Supply has expired")

    amount_cents = ps.dollars_to_cents(supply.price)
    if amount_cents < ps.MIN_ORDER_AMOUNT_CENTS:
        raise HTTPException(status_code=400, detail="Supply price must be at least $1.00 USD")

    provider = session.get(User, supply.user_id)
    if not provider or not _refresh_connect_onboarded_if_needed(provider, session):
        raise HTTPException(
            status_code=400,
            detail="PROVIDER_NOT_ONBOARDED: 供给者尚未完成收款账户设置，暂时无法预订",
        )

    defer_auth = ps.should_defer_authorization(supply.valid_from, now=now)

    if defer_auth:
        if not _ensure_user_has_payment_method(current_user, session):
            raise HTTPException(
                status_code=402,
                detail="PAYMENT_METHOD_REQUIRED: 预约 5 天后的服务需先绑定支付卡",
            )
        order = Order(
            consumer_id=current_user.id,
            provider_id=supply.user_id,
            supply_id=supply.id,
            amount=supply.price,
            currency=ps.STRIPE_CURRENCY,
            amount_cents=amount_cents,
            status="matched",
            payment_status="pending_auth",
        )
        supply.status = "matched"
        session.add(order)
        session.add(supply)
        session.flush()
        session.add(OrderLog(order_id=order.id, operator_id=current_user.id, action="create", previous_status=None, new_status="matched"))
        session.add(SupplyLog(supply_id=supply.id, operator_id=current_user.id, action="match", previous_status="created", new_status="matched"))
        session.commit()
        session.refresh(order)
        return {
            "status": "success",
            "requires_payment_sheet": False,
            "order_id": order.id,
            "payment_status": order.payment_status,
            "message": "Supply booked (deferred authorization)",
            "start_time": supply.valid_from,
        }

    # 5 天内开播: 创建 pending_payment 锁单并返回 PaymentSheet 预授权参数
    customer_id = ps.ensure_stripe_customer(current_user, session)
    order = Order(
        consumer_id=current_user.id,
        provider_id=supply.user_id,
        supply_id=supply.id,
        amount=supply.price,
        currency=ps.STRIPE_CURRENCY,
        amount_cents=amount_cents,
        status="pending_payment",
        payment_status="pending_payment",
    )
    supply.status = "pending_payment"
    session.add(order)
    session.add(supply)
    session.flush()

    idem_key = f"book_auth_order_{order.id}"
    try:
        intent_bundle = ps.create_on_session_hold_intent(
            order_id=order.id or 0,
            amount_cents=amount_cents,
            currency=ps.STRIPE_CURRENCY,
            customer_id=customer_id,
            metadata={
                "order_id": str(order.id),
                "supply_id": str(supply.id),
                "consumer_id": current_user.id,
                "provider_id": supply.user_id,
            },
            idempotency_key=idem_key,
        )
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=400, detail=f"创建预授权支付单失败: {str(e)}")

    order.stripe_payment_intent_id = intent_bundle["payment_intent_id"]
    session.add(order)
    session.commit()
    session.refresh(order)

    return {
        "status": "requires_payment",
        "requires_payment_sheet": True,
        "order_id": order.id,
        "client_secret": intent_bundle["client_secret"],
        "ephemeral_key": intent_bundle["ephemeral_key"],
        "customer_id": intent_bundle["customer_id"],
        "amount_cents": amount_cents,
        "currency": ps.STRIPE_CURRENCY,
        "start_time": supply.valid_from,
    }


@app.post("/orders/{order_id}/confirm-auth")
async def confirm_booking_auth(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """前端完成 Supply 预订的 PaymentSheet 预授权后确认成单"""
    order = session.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    if order.consumer_id != current_user.id:
        raise HTTPException(status_code=403, detail="Permission denied")
    if order.status == "matched" and order.payment_status == "authorized":
        return {"status": "success", "order_id": order.id, "order_status": order.status, "payment_status": order.payment_status}
    if order.status != "pending_payment" or not order.stripe_payment_intent_id:
        raise HTTPException(status_code=400, detail=f"Order cannot confirm auth in status: {order.status}")

    pi_info = ps.retrieve_payment_intent_status(order.stripe_payment_intent_id)
    if pi_info["status"] not in ["requires_capture", "succeeded"]:
        raise HTTPException(status_code=400, detail=f"预授权尚未完成，当前状态: {pi_info['status']}")

    order.status = "matched"
    order.payment_status = "authorized" if pi_info["status"] == "requires_capture" else "captured"
    if pi_info.get("latest_charge"):
        order.stripe_charge_id = pi_info["latest_charge"]
    session.add(order)

    if order.supply_id:
        supply = session.get(Supply, order.supply_id)
        if supply and supply.status in ["pending_payment", "created"]:
            supply.status = "matched"
            session.add(supply)
            session.add(SupplyLog(supply_id=supply.id, operator_id=current_user.id, action="match", previous_status="created", new_status="matched"))

    session.add(OrderLog(order_id=order.id, operator_id=current_user.id, action="create", previous_status="pending_payment", new_status="matched"))
    _log_payment_event(
        session,
        action="authorize",
        status_str="succeeded",
        order_id=order.id,
        user_id=current_user.id,
        amount_cents=_get_order_amount_cents(order),
        currency=order.currency,
        stripe_object_id=order.stripe_payment_intent_id,
        detail="supply_book_payment_sheet",
    )
    session.commit()

    # 同步买家刚刚在 PaymentSheet 中保存的默认卡
    try:
        ps.sync_user_default_payment_method(current_user, session, payment_method_id=pi_info.get("payment_method"))
    except Exception as e:
        print(f"Notice syncing card after booking auth: {e}")

    return {"status": "success", "order_id": order.id, "order_status": order.status, "payment_status": order.payment_status}


@app.post("/orders/{order_id}/abort-booking")
async def abort_booking(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """前端取消/关闭 PaymentSheet 时立即释放锁单，让供给回归池子"""
    order = session.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    if order.consumer_id != current_user.id:
        raise HTTPException(status_code=403, detail="Permission denied")
    if order.status != "pending_payment":
        return {"status": "success", "message": "Order is not pending_payment"}

    _release_order_authorization(session, order, operator_id=current_user.id, reason="booking_aborted")
    order.status = "canceled"
    session.add(order)
    if order.supply_id:
        supply = session.get(Supply, order.supply_id)
        if supply and supply.status == "pending_payment":
            supply.status = "created"
            session.add(supply)
    session.add(OrderLog(order_id=order.id, operator_id=current_user.id, action="abort_booking", previous_status="pending_payment", new_status="canceled"))
    session.commit()
    return {"status": "success", "message": "Booking aborted"}


@app.get("/orders/{order_id}/cancel-preview", response_model=CancelPreviewResponse)
async def get_cancel_preview(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """取消前预估违约金，用于客户端弹窗明确提示用户"""
    order = session.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    if current_user.id not in [order.consumer_id, order.provider_id]:
        raise HTTPException(status_code=403, detail="Permission denied")

    is_consumer = current_user.id == order.consumer_id
    if order.status != "matched":
        return CancelPreviewResponse(
            can_cancel=False,
            is_consumer=is_consumer,
            penalty_cents=0,
            penalty_amount=0.0,
            currency=order.currency or ps.STRIPE_CURRENCY,
            rule_code="not_cancelable",
            message=f"当前订单状态 ({order.status}) 不支持取消",
        )

    if not is_consumer:
        return CancelPreviewResponse(
            can_cancel=True,
            is_consumer=False,
            penalty_cents=0,
            penalty_amount=0.0,
            currency=order.currency or ps.STRIPE_CURRENCY,
            rule_code="provider_cancel_free_to_consumer",
            message="作为供给者取消订单将全额释放消费者的冻结资金（不扣费），但会记录您的爽约记录。",
        )

    start_time, _ = _get_order_time_window(order, session)
    amount_cents = _get_order_amount_cents(order)
    penalty_cents, rule_code = ps.calculate_consumer_cancel_penalty_cents(
        amount_cents=amount_cents,
        order_created_at=order.created_at,
        start_time=start_time,
    )
    penalty_amount = ps.cents_to_dollars(penalty_cents)

    if rule_code == "late_cancel_30pct":
        msg = f"距开播不足 30 分钟，此时取消将扣除 30% 违约金（${penalty_amount:.2f} USD）赔付给供给者，其余预授权额度自动释放。"
    elif rule_code == "grace_normal_fee":
        msg = f"成单 2 分钟内取消适用基础取消费（${penalty_amount:.2f} USD）赔付给供给者，其余预授权额度自动释放。"
    else:
        msg = f"取消已匹配订单将扣除 ${penalty_amount:.2f} USD 取消费赔付给供给者，其余预授权额度自动释放。"

    return CancelPreviewResponse(
        can_cancel=True,
        is_consumer=True,
        penalty_cents=penalty_cents,
        penalty_amount=penalty_amount,
        currency=order.currency or ps.STRIPE_CURRENCY,
        rule_code=rule_code,
        message=msg,
    )


@app.get("/orders", response_model=List[OrderWithDetails])
async def get_orders(
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    获取当前用户的订单列表 (作为消费者或供给者)，包含用户与支付结算信息
    """
    Consumer = aliased(User)
    Provider = aliased(User)

    # pyrefly: ignore [no-matching-overload]
    statement = select(Order, Consumer, Provider, Task, Supply).join(
        Consumer, Order.consumer_id == Consumer.id
    ).join(
        Provider, Order.provider_id == Provider.id
    ).outerjoin(
        Task, Order.task_id == Task.id
    ).outerjoin(
        Supply, Order.supply_id == Supply.id
    ).where(
        (Order.consumer_id == current_user.id) | 
        (Order.provider_id == current_user.id)
    ).where(
        Order.status != "pending_payment"
    )
    
    results = session.exec(statement).all()
    
    orders_data = [
        _build_order_with_details(order, consumer, provider, task, supply)
        for order, consumer, provider, task, supply in results
    ]

    active_priority = {
        "live_start": 0,
        "matched": 1,
        "pending_settlement": 2,
        "disputed": 3,
        "live_end": 4,
    }
    orders_data.sort(key=lambda x: (
        active_priority.get(x.status, 9),
        x.start_time if x.status == "matched" and x.start_time else datetime.max,
        -x.created_at.timestamp()
    ))
    
    return orders_data

@app.get("/orders/{order_id}", response_model=OrderWithDetails)
async def get_order_detail(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    获取单个订单的详细信息
    """
    Consumer = aliased(User)
    Provider = aliased(User)

    # pyrefly: ignore [no-matching-overload]
    statement = select(Order, Consumer, Provider, Task, Supply).join(
        Consumer, Order.consumer_id == Consumer.id
    ).join(
        Provider, Order.provider_id == Provider.id
    ).outerjoin(
        Task, Order.task_id == Task.id
    ).outerjoin(
        Supply, Order.supply_id == Supply.id
    ).where(Order.id == order_id)
    
    result = session.exec(statement).first()
    
    if not result:
        raise HTTPException(status_code=404, detail="Order not found")
        
    order, consumer, provider, task, supply = result
    
    # 权限校验：只能查看与自己相关的订单
    if current_user.id not in [order.consumer_id, order.provider_id]:
        raise HTTPException(status_code=403, detail="Permission denied")

    return _build_order_with_details(order, consumer, provider, task, supply)


@app.post("/orders/{order_id}/confirm")
async def confirm_order_completion(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """消费者在通话结束后主动确认完成，立刻执行 Capture + Transfer (扣 5% 抽佣) -> paid"""
    order = session.exec(
        select(Order).where(Order.id == order_id).with_for_update()
    ).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    if order.consumer_id != current_user.id:
        raise HTTPException(status_code=403, detail="只有消费者可以确认服务完成")
    if order.status == "paid":
        return {"status": "success", "order_status": "paid", "message": "订单已完成结算"}
    if order.status not in ["live_end", "pending_settlement"]:
        raise HTTPException(status_code=400, detail=f"当前状态 ({order.status}) 不可确认结算")

    try:
        _settle_order_capture_and_transfer(
            session=session,
            order=order,
            operator_id=current_user.id,
            reason="consumer_confirm",
        )
        session.commit()
    except Exception as e:
        session.rollback()
        raise HTTPException(status_code=400, detail=f"结算失败: {str(e)}")

    return {
        "status": "success",
        "order_status": order.status,
        "payment_status": order.payment_status,
        "transfer_status": order.transfer_status,
        "captured_amount_cents": order.captured_amount_cents,
        "platform_fee_cents": order.platform_fee_cents,
        "provider_payout_cents": order.provider_payout_cents,
    }


@app.post("/orders/{order_id}/dispute")
async def dispute_order(
    order_id: int,
    req: DisputeRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """消费者在 24 小时冷静期内发起止付/申诉，暂停自动扣款与打款"""
    order = session.exec(
        select(Order).where(Order.id == order_id).with_for_update()
    ).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    if order.consumer_id != current_user.id:
        raise HTTPException(status_code=403, detail="只有消费者可以发起止付申诉")
    if order.status not in ["live_end", "pending_settlement"]:
        raise HTTPException(status_code=400, detail=f"当前状态 ({order.status}) 无法发起申诉")

    prev_status = order.status
    order.status = "disputed"
    order.transfer_status = "held"
    order.settlement_due_at = None
    order.dispute_reason = req.reason.strip()
    session.add(order)
    session.add(OrderLog(
        order_id=order.id,
        operator_id=current_user.id,
        action="dispute",
        previous_status=prev_status,
        new_status="disputed",
    ))
    _log_payment_event(
        session,
        action="dispute",
        status_str="pending",
        order_id=order.id,
        user_id=current_user.id,
        amount_cents=_get_order_amount_cents(order),
        currency=order.currency,
        stripe_object_id=order.stripe_payment_intent_id,
        detail=order.dispute_reason,
    )
    session.commit()
    return {"status": "success", "order_status": order.status, "message": "已申请止付，结算已暂停等待平台处理"}


@app.post("/admin/orders/{order_id}/resolve")
async def admin_resolve_dispute(
    order_id: int,
    req: AdminResolveRequest,
    x_admin_key: Optional[str] = Header(default=None),
    session: Session = Depends(get_session),
):
    """平台裁决争议订单: release (全额释放) / partial_capture (部分扣款并打给供给者) / full_payout (全额放款)"""
    expected_key = os.getenv("ADMIN_API_KEY", "dev-admin-key")
    if x_admin_key != expected_key:
        raise HTTPException(status_code=403, detail="Invalid admin key")

    order = session.exec(
        select(Order).where(Order.id == order_id).with_for_update()
    ).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    if order.status != "disputed":
        raise HTTPException(status_code=400, detail="Only disputed orders can be resolved")

    if req.action == "release":
        _release_order_authorization(session, order, operator_id="admin", reason="dispute_release")
        order.status = "canceled"
        session.add(order)
        session.add(OrderLog(order_id=order.id, operator_id="admin", action="dispute_release", previous_status="disputed", new_status="canceled"))
        session.commit()
        return {"status": "success", "order_status": order.status, "payment_status": order.payment_status}

    if req.action == "partial_capture":
        amount_cents = _get_order_amount_cents(order)
        if not req.capture_amount_cents or req.capture_amount_cents < ps.NORMAL_CANCEL_FEE_CENTS or req.capture_amount_cents > amount_cents:
            raise HTTPException(status_code=400, detail=f"capture_amount_cents must be between {ps.NORMAL_CANCEL_FEE_CENTS} and {amount_cents}")
        _settle_order_capture_and_transfer(
            session=session,
            order=order,
            operator_id="admin",
            reason="dispute_partial_payout",
            capture_amount_cents=req.capture_amount_cents,
        )
        session.commit()
        return {"status": "success", "order_status": order.status, "captured_amount_cents": order.captured_amount_cents}

    if req.action == "full_payout":
        _settle_order_capture_and_transfer(
            session=session,
            order=order,
            operator_id="admin",
            reason="dispute_full_payout",
        )
        session.commit()
        return {"status": "success", "order_status": order.status, "captured_amount_cents": order.captured_amount_cents}

    raise HTTPException(status_code=400, detail="Invalid action. Must be release, partial_capture, or full_payout")

# --- Agora 通话路由 ---

@app.get("/agora/rtm-token")
async def get_rtm_token(
    current_user: User = Depends(get_current_user)
):
    """
    获取 Agora RTM Token (用于 App 启动时登录信令系统)
    """
    agora_uid = current_user.id
    rtm_token = auth_utils.create_agora_rtm_token(agora_uid)
    
    return {
        "app_id": auth_utils.AGORA_APP_ID,
        "rtm_token": rtm_token,
        "uid": agora_uid
    }

@app.get("/agora/rtc-token")
async def get_rtc_token(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    获取 Agora RTC Token (用于订单内的音视频通话)
    """
    order = session.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    # 1. 权限校验: 只有订单的双方可以获取 Token
    if current_user.id not in [order.consumer_id, order.provider_id]:
        raise HTTPException(status_code=403, detail="Permission denied: Not a participant of this order")
        
    # 2. 状态校验: 只有进行中或冷静期可重连的订单允许通话
    allow_rtc = order.status in ["matched", "live_start", "live_end", "pending_settlement"]

    # 3. 生成 Token
    agora_uid = current_user.id
    channel_name = f"order_{order.id}"
    
    # 计算对方的 UID (Peer UID)
    if current_user.id == order.consumer_id:
        peer_user_id = order.provider_id
    else:
        peer_user_id = order.consumer_id
    peer_uid = peer_user_id

    # 仅在允许通话的状态下生成 RTC Token，否则返回 None
    token = None
    if allow_rtc:
        token = auth_utils.create_agora_token(channel_name, agora_uid)
    
    print(f"[Agora Debug] User={agora_uid} requesting RTC Token for Channel={channel_name}")
    
    return {
        "app_id": auth_utils.AGORA_APP_ID,
        "token": token,
        "channel_name": channel_name,
        "uid": agora_uid, # 返回处理后的 UID (无减号)
        "peer_uid": peer_uid # 返回对方的 UID，用于 P2P 消息
    }

@app.post("/orders/{order_id}/live-join")
async def join_live_call(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    用户进入视频通话。
    当第二个用户进入时，将订单状态从 matched/live_end 修改为 live_start，并记录日志。
    """
    order = session.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    if current_user.id not in [order.consumer_id, order.provider_id]:
        raise HTTPException(status_code=403, detail="Permission denied")
        
    # 允许在 live_end / pending_settlement 状态下重新加入
    if order.status not in ["matched", "live_start", "live_end", "pending_settlement"]:
        raise HTTPException(status_code=400, detail=f"Cannot join call in current status: {order.status}")

    if order.status == "live_start":
        return {"status": "success", "order_status": order.status}

    # 1. 记录该用户的加入动作并首先提交，防止双方并发进入时产生 Race Condition
    session.add(OrderLog(
        order_id=order.id, 
        operator_id=current_user.id, 
        action="join_call", 
        previous_status=order.status, 
        new_status=order.status
    ))
    session.commit()
    
    # 刷新订单对象以获取最新的数据库状态
    session.refresh(order)

    # 2. 判断对方是否“在房间里” (通过最新的 join/leave 日志判断)
    other_user_id = order.provider_id if current_user.id == order.consumer_id else order.consumer_id
    
    latest_log_for_other = session.exec(
        select(OrderLog)
        .where(
            OrderLog.order_id == order.id,
            OrderLog.operator_id == other_user_id,
            # pyrefly: ignore [missing-attribute]
            OrderLog.action.in_(["join_call", "leave_call"])
        )
        # pyrefly: ignore [missing-attribute]
        .order_by(OrderLog.id.desc())
    ).first()

    other_is_in = latest_log_for_other and latest_log_for_other.action == "join_call"


    # 3. 如果对方在，则将订单状态升级为 live_start，并开始计时
    if other_is_in and order.status in ["matched", "live_end", "pending_settlement"]:
        prev_status = order.status
        order.status = "live_start"
        order.live_session_started_at = datetime.utcnow()
        order.settlement_due_at = None
        session.add(order)
        
        # 记录状态变更日志
        session.add(OrderLog(
            order_id=order.id, 
            operator_id=current_user.id, 
            action="live_start", 
            previous_status=prev_status, 
            new_status="live_start"
        ))
        session.commit()

    return {"status": "success", "order_status": order.status}

@app.post("/orders/{order_id}/live-leave")
async def leave_live_call(
    order_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    用户退出视频通话。
    累计双方同时在线秒数；若累计达到最低有效时长 (默认 30 秒)，进入 pending_settlement 并启动 24 小时冷静期倒计时；否则进入 live_end。
    """
    order = session.get(Order, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    if current_user.id not in [order.consumer_id, order.provider_id]:
        raise HTTPException(status_code=403, detail="Permission denied")

    now = datetime.utcnow()

    # 记录该用户的退出动作
    session.add(OrderLog(
        order_id=order.id, 
        operator_id=current_user.id, 
        action="leave_call", 
        previous_status=order.status, 
        new_status=order.status
    ))

    # 只有在 live_start 状态下，有一方退出时，累计时长并切换状态
    if order.status == "live_start":
        prev_status = order.status
        if order.live_session_started_at:
            elapsed = max(0, int((now - order.live_session_started_at).total_seconds()))
            order.live_duration_seconds = (order.live_duration_seconds or 0) + elapsed
            order.live_session_started_at = None

        if (order.live_duration_seconds or 0) >= ps.MIN_LIVE_DURATION_SECONDS:
            order.status = "pending_settlement"
            order.settlement_due_at = now + timedelta(hours=ps.SETTLEMENT_COOLDOWN_HOURS)
            action_name = "enter_pending_settlement"
        else:
            order.status = "live_end"
            action_name = "live_end"

        session.add(order)
        session.add(OrderLog(
            order_id=order.id, 
            operator_id=current_user.id, 
            action=action_name, 
            previous_status=prev_status, 
            new_status=order.status
        ))

    session.commit()
    return {
        "status": "success",
        "order_status": order.status,
        "live_duration_seconds": order.live_duration_seconds,
        "settlement_due_at": order.settlement_due_at,
    }

@app.post("/messages/send")
async def save_chat_message(
    msg_in: ChatMessageCreate,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    保存聊天记录 (客户端通过 RTM 发送消息时同步调用此接口)
    """
    order = session.get(Order, msg_in.order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    
    # 根据当前用户和订单关系，自动推断接收者，防止伪造
    if current_user.id == order.consumer_id:
        receiver_id = order.provider_id
    elif current_user.id == order.provider_id:
        receiver_id = order.consumer_id
    else:
        raise HTTPException(status_code=403, detail="Permission denied: Not a participant")

    chat_msg = ChatMessage(
        order_id=order.id,
        sender_id=current_user.id,
        receiver_id=receiver_id,
        content=msg_in.content,
        msg_type=msg_in.type,
        client_timestamp=msg_in.timestamp
    )
    session.add(chat_msg)
    session.commit()
    session.refresh(chat_msg)
    return {"status": "success", "msg_id": chat_msg.id}

@app.get("/messages/history", response_model=List[ChatMessage])
async def get_chat_history(
    order_id: Optional[int] = None,
    since_id: Optional[int] = Query(None, description="上次同步的消息ID (用于增量同步)"),
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    获取聊天历史记录。
    - 场景1 (App启动): 不传 order_id，传本地最新一条消息的 since_id，拉取所有新消息。
    - 场景2 (进入某订单): 传 order_id，拉取该订单的所有历史。
    """
    statement = select(ChatMessage).where(
        (ChatMessage.sender_id == current_user.id) | 
        (ChatMessage.receiver_id == current_user.id)
    )
    
    if order_id:
        statement = statement.where(ChatMessage.order_id == order_id)
    
    if since_id:
        # pyrefly: ignore [unsupported-operation]
        statement = statement.where(ChatMessage.id > since_id)
        
    # 按 ID 升序排列 (旧 -> 新)，方便客户端追加到 UI 底部
    # pyrefly: ignore [missing-attribute]
    statement = statement.order_by(ChatMessage.id.asc())
    
    return session.exec(statement).all()

@app.get("/unread-counts")
async def get_unread_counts(
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    获取全局未读消息计数 (App 启动/重连时调用)
    返回格式: {"order_id_1": 5, "order_id_2": 1}
    """
    # 使用聚合查询一次性计算所有订单的未读数，避免 N+1 查询
    # 逻辑: 统计 receiver_id 是我，且 消息ID > 我的 last_read_msg_id 的消息数量
    statement = (
        # pyrefly: ignore [bad-argument-type]
        select(ChatMessage.order_id, func.count(ChatMessage.id))
        .outerjoin(
            OrderReadStatus, 
            # pyrefly: ignore [bad-argument-type]
            (OrderReadStatus.order_id == ChatMessage.order_id) & 
            (OrderReadStatus.user_id == current_user.id)
        )
        .where(ChatMessage.receiver_id == current_user.id)
        .where(ChatMessage.id > func.coalesce(OrderReadStatus.last_read_msg_id, 0))
        # pyrefly: ignore [bad-argument-type]
        .group_by(ChatMessage.order_id)
    )
    
    results = session.exec(statement).all()
    return {order_id: count for order_id, count in results}

@app.post("/read-ack")
async def ack_read_message(
    req: ReadAckRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(get_current_user)
):
    """
    提交已读回执 (进入聊天页面时调用)
    """
    # 查询或创建阅读状态记录
    read_status = session.exec(select(OrderReadStatus).where(
        OrderReadStatus.order_id == req.order_id,
        OrderReadStatus.user_id == current_user.id
    )).first()
    
    if not read_status:
        read_status = OrderReadStatus(order_id=req.order_id, user_id=current_user.id, last_read_msg_id=req.latest_message_id)
        session.add(read_status)
    else:
        # 仅当新 ID 更大时更新 (防止乱序请求导致回退)
        if req.latest_message_id > read_status.last_read_msg_id:
            read_status.last_read_msg_id = req.latest_message_id
            read_status.updated_at = datetime.utcnow()
            session.add(read_status)
            
    session.commit()
    return {"status": "success"}

# --- Stripe 支付 & 收款 (Connect Express) 路由 ---

@app.post("/stripe/setup-intent", response_model=SetupIntentResponse)
async def create_setup_intent(
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session)
):
    """
    消费者绑卡接口：获取 Stripe SetupIntent client_secret + ephemeral_key + customer_id
    """
    try:
        bundle = ps.create_setup_intent_bundle(current_user, session)
        return SetupIntentResponse(
            client_secret=bundle["client_secret"],
            customer_id=bundle["customer_id"],
            ephemeral_key=bundle["ephemeral_key"],
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Stripe SetupIntent error: {str(e)}")


@app.post("/stripe/payment-methods/sync")
async def sync_payment_methods(
    req: Optional[PaymentMethodSyncRequest] = None,
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session),
):
    """前端 PaymentSheet 绑卡成功后，同步并保存默认付款卡摘要"""
    try:
        pm_id = req.payment_method_id if req else None
        result = ps.sync_user_default_payment_method(current_user, session, payment_method_id=pm_id)
        _log_payment_event(
            session,
            action="sync_pm",
            status_str="succeeded" if result["has_payment_method"] else "skipped",
            user_id=current_user.id,
            stripe_object_id=result.get("payment_method_id"),
            detail=f"{result.get('card_brand')} ****{result.get('card_last4')}",
        )
        session.commit()
        return {"status": "success", **result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Sync payment method error: {str(e)}")


@app.get("/stripe/return", response_class=HTMLResponse)
async def stripe_onboarding_return():
    return """
    <html><head><meta name="viewport" content="width=device-width, initial-scale=1.0"></head>
    <body style="font-family:-apple-system,sans-serif;text-align:center;padding:48px 24px;">
      <h2>收款账户信息已提交</h2>
      <p style="color:#666;">请返回 Livearth App，状态将自动刷新。</p>
      <a href="livearth://stripe-return" style="display:inline-block;margin-top:20px;padding:12px 24px;background:#ff9800;color:#fff;text-decoration:none;border-radius:8px;font-weight:bold;">返回 Livearth App</a>
    </body></html>
    """


@app.get("/stripe/refresh", response_class=HTMLResponse)
async def stripe_onboarding_refresh():
    return """
    <html><head><meta name="viewport" content="width=device-width, initial-scale=1.0"></head>
    <body style="font-family:-apple-system,sans-serif;text-align:center;padding:48px 24px;">
      <h2>认证链接已过期</h2>
      <p style="color:#666;">请返回 Livearth App 重新点击「设置收款账户」获取新链接。</p>
      <a href="livearth://stripe-refresh" style="display:inline-block;margin-top:20px;padding:12px 24px;background:#ff9800;color:#fff;text-decoration:none;border-radius:8px;font-weight:bold;">返回 Livearth App</a>
    </body></html>
    """


@app.post("/stripe/connect/account-link", response_model=ConnectAccountLinkResponse)
async def create_connect_account_link(
    refresh_url: str = Query(default="http://127.0.0.1:8080/stripe/refresh"),
    return_url: str = Query(default="http://127.0.0.1:8080/stripe/return"),
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session)
):
    """
    供给者收款绑卡接口 (Stripe Accounts v2)：创建/获取 Connect Express Recipient 账户并生成 Onboarding Link
    """
    if not ps.IS_STRIPE_CONFIGURED:
        mock_account_id = current_user.stripe_connect_id or f"acct_mock_{current_user.id[:8]}"
        if not current_user.stripe_connect_id:
            current_user.stripe_connect_id = mock_account_id
            session.add(current_user)
            session.commit()
        return ConnectAccountLinkResponse(
            url=f"https://connect.stripe.com/express/onboarding/mock_{mock_account_id}",
            account_id=mock_account_id
        )

    try:
        if not current_user.stripe_connect_id:
            account_id = ps.create_connect_account_v2(current_user)
            current_user.stripe_connect_id = account_id
            session.add(current_user)
            session.commit()

        onboarding_url = ps.create_connect_onboarding_link_v2(
            account_id=current_user.stripe_connect_id,
            refresh_url=refresh_url,
            return_url=return_url,
        )
        return ConnectAccountLinkResponse(
            url=onboarding_url,
            account_id=current_user.stripe_connect_id
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Stripe Connect error: {str(e)}")

@app.get("/stripe/connect/status", response_model=StripeStatusResponse)
async def get_stripe_status(
    current_user: User = Depends(get_current_user),
    session: Session = Depends(get_session)
):
    """
    获取当前用户支付绑卡与收款账号状态 (带懒刷新同步)
    """
    _refresh_connect_onboarded_if_needed(current_user, session)
    if current_user.stripe_customer_id and not current_user.default_payment_method_id:
        try:
            ps.sync_user_default_payment_method(current_user, session)
        except Exception as e:
            print(f"Notice syncing Stripe payment method in status check: {e}")

    return StripeStatusResponse(
        has_customer_id=bool(current_user.stripe_customer_id),
        has_payment_method=bool(current_user.default_payment_method_id),
        card_brand=current_user.card_brand,
        card_last4=current_user.card_last4,
        has_connect_account=bool(current_user.stripe_connect_id),
        stripe_connect_onboarded=current_user.stripe_connect_onboarded,
        stripe_customer_id=current_user.stripe_customer_id,
        stripe_connect_id=current_user.stripe_connect_id
    )

@app.post("/stripe/webhook")
async def stripe_webhook(
    request: Request,
    session: Session = Depends(get_session)
):
    """
    Stripe Webhook 回调路由 (签名校验 + 状态兜底同步)
    """
    payload = await request.body()
    sig_header = request.headers.get("Stripe-Signature", "")

    event = None
    if ps.STRIPE_WEBHOOK_SECRET and ps.IS_STRIPE_CONFIGURED:
        try:
            event = stripe.Webhook.construct_event(payload, sig_header, ps.STRIPE_WEBHOOK_SECRET)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Webhook Error: {str(e)}")
    else:
        try:
            event = json.loads(payload.decode("utf-8"))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid payload: {str(e)}")

    def _get_field(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    event_type = _get_field(event, "type")
    event_data = _get_field(_get_field(event, "data"), "object")

    if event_type == "account.updated" and event_data:
        account_id = _get_field(event_data, "id")
        details_submitted = _get_field(event_data, "details_submitted", False)
        payouts_enabled = _get_field(event_data, "payouts_enabled", False)
        if account_id:
            user = session.exec(select(User).where(User.stripe_connect_id == account_id)).first()
            if user and (details_submitted or payouts_enabled):
                user.stripe_connect_onboarded = True
                session.add(user)
                _log_payment_event(session, action="webhook", user_id=user.id, stripe_object_id=account_id, detail="account.updated:onboarded")
                session.commit()

    elif event_type == "setup_intent.succeeded" and event_data:
        customer_id = _get_field(event_data, "customer")
        pm_id = _get_field(event_data, "payment_method")
        if customer_id:
            user = session.exec(select(User).where(User.stripe_customer_id == customer_id)).first()
            if user:
                try:
                    ps.sync_user_default_payment_method(user, session, payment_method_id=pm_id if isinstance(pm_id, str) else None)
                    _log_payment_event(session, action="webhook", user_id=user.id, stripe_object_id=_get_field(event_data, "id"), detail="setup_intent.succeeded")
                    session.commit()
                except Exception as e:
                    print(f"Webhook setup_intent sync notice: {e}")

    elif event_type == "payment_intent.amount_capturable_updated" and event_data:
        # 预授权冻结成功兜底 (防止客户端 PaymentSheet 完成后闪退未调 confirm-auth)
        pi_id = _get_field(event_data, "id")
        metadata = _get_field(event_data, "metadata") or {}
        order_id = _get_field(metadata, "order_id")
        order = session.get(Order, int(order_id)) if order_id else session.exec(select(Order).where(Order.stripe_payment_intent_id == pi_id)).first()
        if order and order.status == "pending_payment":
            order.status = "matched"
            order.payment_status = "authorized"
            order.stripe_payment_intent_id = pi_id
            session.add(order)
            if order.supply_id:
                sup = session.get(Supply, order.supply_id)
                if sup and sup.status in ["pending_payment", "created"]:
                    sup.status = "matched"
                    session.add(sup)
            session.add(OrderLog(order_id=order.id, operator_id="stripe_webhook", action="webhook_auth_confirmed", previous_status="pending_payment", new_status="matched"))
            _log_payment_event(session, action="webhook", order_id=order.id, stripe_object_id=pi_id, detail="payment_intent.amount_capturable_updated")
            session.commit()

    elif event_type == "payment_intent.succeeded" and event_data:
        pi_id = _get_field(event_data, "id")
        metadata = _get_field(event_data, "metadata") or {}
        order_id = _get_field(metadata, "order_id")
        order = session.get(Order, int(order_id)) if order_id else session.exec(select(Order).where(Order.stripe_payment_intent_id == pi_id)).first()
        if order:
            latest_charge = _get_field(event_data, "latest_charge")
            amount_received = _get_field(event_data, "amount_received") or 0
            if isinstance(latest_charge, str):
                order.stripe_charge_id = latest_charge
            if amount_received:
                order.captured_amount_cents = int(amount_received)
            if order.status != "canceled":
                order.status = "paid"
                order.payment_status = "captured"
            session.add(order)
            _log_payment_event(session, action="webhook", order_id=order.id, amount_cents=int(amount_received), stripe_object_id=pi_id, detail="payment_intent.succeeded")
            session.commit()

    elif event_type == "payment_intent.canceled" and event_data:
        pi_id = _get_field(event_data, "id")
        order = session.exec(select(Order).where(Order.stripe_payment_intent_id == pi_id)).first()
        if order:
            order.payment_status = "canceled"
            session.add(order)
            _log_payment_event(session, action="webhook", order_id=order.id, stripe_object_id=pi_id, detail="payment_intent.canceled")
            session.commit()

    elif event_type == "payment_intent.payment_failed" and event_data:
        pi_id = _get_field(event_data, "id")
        order = session.exec(select(Order).where(Order.stripe_payment_intent_id == pi_id)).first()
        if order:
            order.payment_status = "failed"
            session.add(order)
            _log_payment_event(session, action="webhook", status_str="failed", order_id=order.id, stripe_object_id=pi_id, detail="payment_intent.payment_failed")
            session.commit()

    elif event_type == "charge.dispute.created" and event_data:
        pi_id = _get_field(event_data, "payment_intent")
        charge_id = _get_field(event_data, "charge")
        order = None
        if pi_id:
            order = session.exec(select(Order).where(Order.stripe_payment_intent_id == pi_id)).first()
        if not order and charge_id:
            order = session.exec(select(Order).where(Order.stripe_charge_id == charge_id)).first()
        if order:
            prev_status = order.status
            order.status = "disputed"
            order.transfer_status = "held"
            order.dispute_reason = f"stripe_chargeback:{_get_field(event_data, 'reason', 'unknown')}"
            session.add(order)
            session.add(OrderLog(order_id=order.id, operator_id="stripe_webhook", action="charge_dispute", previous_status=prev_status, new_status="disputed"))
            _log_payment_event(session, action="webhook", status_str="pending", order_id=order.id, stripe_object_id=_get_field(event_data, "id"), detail=order.dispute_reason)
            session.commit()

    return {"status": "success"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)

