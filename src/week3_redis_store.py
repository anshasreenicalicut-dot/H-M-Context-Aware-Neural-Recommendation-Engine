import json
import redis

from .week3_config import (
    REDIS_HOST, REDIS_PORT, REDIS_DB, REDIS_PASSWORD,
    REDIS_PREFIX
)


def get_redis():
    client = redis.Redis(
        host=REDIS_HOST,
        port=REDIS_PORT,
        db=REDIS_DB,
        password=REDIS_PASSWORD,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=10,
    )
    client.ping()
    return client


def save_customer_profiles(client, records):
    pipe = client.pipeline(transaction=False)
    count = 0
    for record in records:
        customer_id = str(record["customer_id"])
        key = f"{REDIS_PREFIX}:customer:{customer_id}"
        pipe.set(key, json.dumps(record, ensure_ascii=False, default=str))
        count += 1
        if count % 1000 == 0:
            pipe.execute()
    pipe.execute()
    return count


def get_customer_profile(client, customer_id):
    key = f"{REDIS_PREFIX}:customer:{customer_id}"
    raw = client.get(key)
    return json.loads(raw) if raw else None


def save_item_metadata(client, records):
    pipe = client.pipeline(transaction=False)
    count = 0
    for record in records:
        article_id = str(record["article_id"])
        key = f"{REDIS_PREFIX}:item:{article_id}"
        pipe.set(key, json.dumps(record, ensure_ascii=False, default=str))
        count += 1
        if count % 1000 == 0:
            pipe.execute()
    pipe.execute()
    return count


def save_item_vector(client, article_id, vector):
    key = f"{REDIS_PREFIX}:item_vector:{article_id}"
    client.set(key, json.dumps([float(x) for x in vector]))


def get_item_metadata(client, article_id):
    raw = client.get(f"{REDIS_PREFIX}:item:{article_id}")
    return json.loads(raw) if raw else None
