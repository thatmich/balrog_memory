#!/bin/bash
# Runs naive vs RAG agent on TextWorld for comparison

set -e

echo "=== Running Naive Baseline ==="
python eval.py \
  agent.type=naive \
  client.client_name=claude \
  client.model_id=claude-haiku-4-5-20251001 \
  envs.names=textworld \
  eval.num_episodes.textworld=10 \
  eval.num_workers=4

echo ""
echo "=== Running RAG Agent ==="
python eval.py \
  agent.type=rag \
  client.client_name=claude \
  client.model_id=claude-haiku-4-5-20251001 \
  envs.names=textworld \
  eval.num_episodes.textworld=10 \
  eval.num_workers=4

echo ""
echo "=== Done. Check results/ for comparison ==="
