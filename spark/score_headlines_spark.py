"""Distributed FinBERT scoring with Apache Spark (pandas UDFs).

The single-GPU path (``quantnews.sentiment.score``) handles the 387k headlines of
the 49-stock universe in ~6 minutes.  The full FNSPID corpus has ~15.7M
headlines; this job scales the same scoring across a Spark cluster:

* headlines are read as a Spark DataFrame and de-duplicated,
* ``rdd.mapPartitions`` loads the (LoRA-merged) model once per partition and
  scores the partition's headlines in GPU/CPU batches of 256 (no per-row model
  calls; no Arrow dependency, so it runs on any JVM version),
* results are written back as Parquet partitioned by year.

    spark-submit spark/score_headlines_spark.py --input data/interim/headlines.parquet \
        --output data/interim/spark_scores --model artifacts/finbert_lora --limit 5000

``--limit`` makes a quick local smoke run; drop it on a cluster.
"""

from __future__ import annotations

import argparse
import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql.types import FloatType, IntegerType, StringType, StructField, StructType

_MODEL = {}


def _load(model_dir: str, base: str):
    if "m" not in _MODEL:
        import os

        import torch

        # several Python workers share each machine: cap intra-op threads to avoid oversubscription
        torch.set_num_threads(int(os.environ.get("SCORER_THREADS", "2")))
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        m = AutoModelForSequenceClassification.from_pretrained(base)
        m = PeftModel.from_pretrained(m, model_dir).merge_and_unload().eval()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL.update(m=m.to(dev), tok=AutoTokenizer.from_pretrained(model_dir), dev=dev)
    return _MODEL["m"], _MODEL["tok"], _MODEL["dev"]


def make_partition_scorer(model_dir: str, base: str):
    def score_partition(rows):
        import torch

        rows = list(rows)
        if not rows:
            return
        m, tok, dev = _load(model_dir, base)
        for i in range(0, len(rows), 256):
            chunk = rows[i:i + 256]
            enc = tok([r["headline"] for r in chunk], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            with torch.no_grad():
                probs = torch.softmax(m(**enc).logits, -1).cpu().numpy()
            for r, p in zip(chunk, probs):
                yield (r["headline"], int(str(r["date"])[:4]), float(p[0]), float(p[1]), float(p[2]))

    return score_partition


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="artifacts/finbert_lora")
    ap.add_argument("--base", default="ProsusAI/finbert")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--collect", action="store_true", help="collect to pandas and write locally (no Hadoop FS needed)")
    a = ap.parse_args()

    # local mode: run the Python workers with the driver's interpreter (same venv, same packages)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = SparkSession.builder.appName("finbert-lora-scoring").getOrCreate()
    df = spark.read.parquet(a.input).select("headline", "date").dropDuplicates(["headline"])
    if a.limit:
        df = df.limit(a.limit)
    schema = StructType([StructField("headline", StringType()), StructField("year", IntegerType()),
                         StructField("p_pos", FloatType()), StructField("p_neg", FloatType()), StructField("p_neu", FloatType())])
    scored = spark.createDataFrame(df.repartition(8).rdd.mapPartitions(make_partition_scorer(a.model, a.base)), schema)
    if a.collect:
        pdf = scored.toPandas()
        pdf.to_parquet(a.output + ".parquet", index=False)
        print(f"scored {len(pdf)} headlines -> {a.output}.parquet")
        print(pdf.describe())
    else:
        scored.write.mode("overwrite").partitionBy("year").parquet(a.output)
    spark.stop()


if __name__ == "__main__":
    main()
