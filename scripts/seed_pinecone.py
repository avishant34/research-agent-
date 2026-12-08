#!/usr/bin/env python3
"""Seed local PRIVATE_KB + PUBLIC_SEED into Pinecone namespaces."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.pinecone_store import seed_pinecone_from_local, get_pinecone_store

if __name__ == "__main__":
    store = get_pinecone_store()
    print("Pinecone ready:", store.ready)
    if store.ready:
        print(seed_pinecone_from_local())
    else:
        print("Set PINECONE_API_KEY first.")
        sys.exit(1)
