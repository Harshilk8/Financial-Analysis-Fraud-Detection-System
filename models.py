from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import os
from datetime import datetime
from sqlalchemy.pool import QueuePool

# Get database URL from environment
DATABASE_URL = os.getenv('DATABASE_URL')

# Add SSL settings only if not already present
if DATABASE_URL:
    # Remove any existing sslmode parameter
    if 'sslmode=' in DATABASE_URL:
        base_url = DATABASE_URL.split('?')[0]
        params = DATABASE_URL.split('?')[1].split('&')
        params = [p for p in params if not p.startswith('sslmode=')]
        DATABASE_URL = base_url + '?' + '&'.join(params) if params else base_url

    # Add sslmode=require parameter
    separator = '&' if '?' in DATABASE_URL else '?'
    DATABASE_URL = f"{DATABASE_URL}{separator}sslmode=require"

# Create engine with connection pooling
engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=5,
    max_overflow=10,
    pool_timeout=30,
    pool_pre_ping=True,  # Enable connection health checks
    connect_args={"options": "-c timezone=utc"}  # Ensure consistent timezone handling
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True)  # Changed from username to email
    password_hash = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    transactions = relationship("Transaction", back_populates="user")

class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    time = Column(Float)
    amount = Column(Float)
    is_fraud = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="transactions")

# Create tables
Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()