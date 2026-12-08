"""Postgres + pgvector: connection and table setup."""
from __future__ import annotations

import os

import psycopg
from pgvector.psycopg import register_vector

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5434/rag")

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    TEXT PRIMARY KEY,   -- e.g. returns-policy#cs256-ov32#3
    index_name  TEXT NOT NULL,      -- which chunking/embedding settings produced it
    doc_id      TEXT NOT NULL,      -- source file name without extension
    position    INT  NOT NULL,      -- 0, 1, 2 ... within the document
    start_char  INT  NOT NULL,      -- where the chunk starts in the original text
    end_char    INT  NOT NULL,
    text        TEXT NOT NULL,
    embedding   vector NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_index_name ON chunks (index_name);
"""


def connect() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
