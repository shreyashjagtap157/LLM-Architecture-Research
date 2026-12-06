
## Open items / next actions

1. **R-3 positional encoding (learned vs RoPE) at 100 steps CPU** — DONE
   `learned`: val_loss=2.4202, params=1,842,048, decode=76.6 tok/s
   `rope`: val_loss=2.1041, params=1,792,896, decode=45.8 tok/s
   RoPE wins by 0.316 val_loss with 49,152 fewer params. Recorded in
   experiment ledger (rows lab-real-posenc-learned-001, lab-real-posenc-rope-001).
   **R-3 full at 2,000 steps on GPU** — IN PROGRESS (PID 5948, background,
   restarted after server crash):
   `--arms learned,rope --steps 2000 --chunk-steps 500 --seeds 7,8,9,10,11
   --out runs/real-corpus-posenc-gpu-chunked`.
   Chunked training: 4 chunks of 500 steps each per arm. `learned` chunk
   0→500 already completed (checkpoint exists), will auto-skip on restart.
   GPU cooling between chunks (~1 min per chunk on GPU).
2. **Record R-3 full results** in status log + experiment ledger — PENDING
   (waiting for background job to complete).
3. **Section 12 grade validation:** confirm all TESTED items pass on current
   commit; document PENDING/GAP items (DONE: all SP-1..EN-6 TESTED).
4. **Update roadmap** after every milestone (Section 20).
5. **Continue R-4+** from research queue after R-3 completes.
