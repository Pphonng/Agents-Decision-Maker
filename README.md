# Agents-Decision-Maker

Hệ thống ra quyết định giao dịch (crypto USDT perpetual trước, CFD sau) dựa trên dữ liệu thị
trường và văn bản có dấu thời gian, kết hợp LLM, time-series foundation model và RL.
Thước đo thành công là **PnL ròng ngoài mẫu sau phí**, không phải độ chính xác dự báo.

- Kế hoạch, lộ trình và tiêu chí gate: [docs/report/bao_cao_ke_hoach_ban_dau.md](docs/report/bao_cao_ke_hoach_ban_dau.md)
- Luật cho AI agent (Gemini / Claude / khác): [AGENTS.md](AGENTS.md). `GEMINI.md` và `CLAUDE.md` chỉ import file này.
- Giai đoạn hiện tại: **GĐ0, nền tảng**. Mới có khung repo, chưa có dữ liệu, mô hình hay code live.

## Cài đặt

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Biến môi trường: sao chép `.env.example` thành `.env` rồi điền giá trị (không commit `.env`).

## Cấu trúc

```text
AGENTS.md / GEMINI.md / CLAUDE.md   luật cho AI agent (AGENTS.md là nguồn chuẩn)
configs/{data,model,backtest,live}  cấu hình YAML
data/{raw,interim,processed}        dữ liệu (gitignored, raw bất biến)
src/
  data/ features/ labels/           dữ liệu, đặc trưng (dùng chung backtest + live), nhãn
  models/{baselines,tsfm,text,decision,rl}   nhánh nghiên cứu 0, A, B, C, D
  backtest/ evaluation/             backtester + mô hình chi phí, metrics, walk-forward, DSR, PBO
  risk/ live/                       luật rủi ro cứng, vòng lặp vận hành (chỉ người chạy)
tests/                              pytest
notebooks/                          khám phá nhanh
research/{literature,hypotheses,experiments}   ghi chú paper, hypothesis card, experiment card
reports/                            đầu ra của từng giai đoạn
docs/                               charter, data catalog, risk policy, runbook, ADR, báo cáo
scripts/  docker/                   entry point CLI, Dockerfile cho live
```

Mỗi thư mục trong `src/` là một package top-level: `from evaluation import ...`.
