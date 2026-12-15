# BÁO CÁO KẾ HOẠCH BAN ĐẦU
## Dự án: Hệ thống giao dịch dựa trên mô hình dự đoán (LLM → Quyết định) cho Crypto / CFD

- **Ngày lập:** 15/12/2026
- **Thành viên:** 2 người (gọi tắt **A** = người đề xuất kiến trúc LLM, **B** = người viết báo cáo này)
- **Trạng thái:** Bản kế hoạch v0.1, cần cả hai thống nhất trước khi bắt đầu Giai đoạn 0
- **Giả định nguồn lực:** mỗi người làm bán thời gian 10–15 giờ/tuần, ngân sách GPU thuê theo giờ, vốn thử nghiệm thật nhỏ (số tiền chấp nhận mất 100%)

---

## 0. Tóm tắt điều hành (đọc phần này trước)

1. **Mục tiêu đúng không phải là "dự đoán giá"** mà là **ra quyết định có kỳ vọng lợi nhuận dương sau phí**. Một mô hình đoán đúng hướng 55% vẫn có thể lỗ nếu phí, trượt giá và funding ăn hết lợi thế. Mọi thứ trong dự án được đo bằng **PnL ròng ngoài mẫu (out-of-sample, net of costs)**, không đo bằng độ chính xác.
2. **Chọn crypto perpetual futures trước, CFD sau.** Crypto có dữ liệu miễn phí và đầy đủ, giao dịch 24/7, API và testnet sẵn có. CFD phụ thuộc broker (rủi ro đối tác, spread do broker tự đặt, broker thường không được cấp phép tại Việt Nam), nên để Giai đoạn mở rộng.
3. **Ý tưởng "LLM chuyển văn bản thành quyết định" vẫn được giữ làm trục nghiên cứu chính**, nhưng phải thắng được các **baseline đơn giản** (momentum, LightGBM trên đặc trưng kỹ thuật) trong cùng một bộ kiểm định. Nghiên cứu học thuật gần đây (Tan và cộng sự, NeurIPS 2024) cho thấy nhiều thành phần LLM trong dự báo chuỗi thời gian không giúp gì so với mô hình nhỏ. Vì vậy phải chứng minh bằng số, không suy ra từ kiến trúc.
4. **Rủi ro lớn nhất không nằm ở mô hình mà ở kiểm định bị sai**: rò rỉ thông tin tương lai (look-ahead), overfit do thử quá nhiều cấu hình, và LLM đã "thuộc" sẵn tin tức và giá trong dữ liệu tiền huấn luyện. Kế hoạch đặt **hạ tầng dữ liệu và backtest chuẩn trước khi train bất kỳ mô hình lớn nào**.
5. Lộ trình gồm **8 giai đoạn (0–7), khoảng 26 tuần để chạy tiền thật quy mô nhỏ**. Mỗi giai đoạn có **đầu ra cụ thể** và một **cổng kiểm duyệt (gate)** với tiêu chí qua/không qua rõ ràng. Không qua cổng thì không đi tiếp.
6. Có sẵn một file **`GEMINI.md`** dùng chung (Claude đọc qua `CLAUDE.md` import, xem Mục 7), để mọi AI agent (Gemini hoặc Claude) làm việc trong repo đều tuân thủ cùng một bộ luật, đặc biệt là luật **không bao giờ tự đặt lệnh thật**.

```mermaid
flowchart LR
    G0["GĐ0 Nền tảng<br/>tuần 1-2"] --> G1["GĐ1 Dữ liệu<br/>tuần 3-5"]
    G1 --> G2["GĐ2 Backtest + Baseline<br/>tuần 5-8"]
    G2 --> G3["GĐ3 Nghiên cứu mô hình<br/>tuần 8-15"]
    G3 --> G4["GĐ4 Kiểm định bền vững<br/>tuần 15-18"]
    G4 --> G5["GĐ5 Paper trading<br/>tuần 18-26"]
    G5 --> G6["GĐ6 Live vốn nhỏ<br/>từ tuần 26"]
    G6 --> G7["GĐ7 Mở rộng"]
    G3 -. "không thắng baseline" .-> G2
    G5 -. "lệch backtest quá ngưỡng" .-> G4
```

---

## 1. Bối cảnh và diễn giải yêu cầu

### 1.1 Từ đoạn hội thoại
| Ý của A | Diễn giải trong kế hoạch |
|---|---|
| "train con LLM decision để trade" | Mô hình nhận đầu vào (văn bản và/hoặc dữ liệu thị trường) và xuất ra **quyết định** (vị thế mục tiêu, độ tự tin), thay vì chỉ xuất ra dự báo giá |
| "giờ tìm dataset đi" | Giai đoạn 1: xây kho dữ liệu point-in-time (giá, funding, open interest, tin tức có dấu thời gian) |
| "nghiên cứu con laya với con jev" | **Giả định, cần A xác nhận:** "laya" = **Lag-Llama** (foundation model cho chuỗi thời gian dựa trên kiến trúc LLaMA) hoặc chính **LLaMA**; "jev" = **JEPA** (Joint-Embedding Predictive Architecture của LeCun, có biến thể **LLM-JEPA** năm 2025). Cả hai đã được đưa vào Hướng A và Hướng C |
| "kiến trúc mới để chuyển từ văn bản thành quyết định, fine-tuning lại" | Hướng C: LLM backbone (đóng băng hoặc LoRA) + bộ mã hóa chuỗi giá + **decision head**, fine-tune theo mục tiêu lợi nhuận đã trừ phí |
| (B) "hay train mô hình học tăng cường" | Hướng D: RL **không dùng để dự đoán từ giá thô**, mà dùng cho lớp **định cỡ vị thế / thực thi** đặt trên tín hiệu đã có. Cách này hợp lý hơn nhiều về mặt dữ liệu |

### 1.2 Mục tiêu dự án (định nghĩa "thành công")
- **Ngắn hạn (6 tháng):** có **một chiến lược** đã qua kiểm định ngoài mẫu và paper trading, đang chạy tiền thật quy mô nhỏ, sai lệch giữa live và backtest nằm trong ngưỡng cho phép.
- **Trung hạn (12 tháng):** danh mục 2–4 chiến lược ít tương quan với nhau, tự động hóa vận hành, có giám sát và kill switch.
- **Dài hạn:** mở rộng sang nhiều sàn và CFD, có thể quản lý vốn lớn hơn (capacity), kiến trúc mô hình đủ tốt để công bố hoặc thương mại hóa.
---

## 2. Những sự thật phải chấp nhận trước khi bắt đầu

| # | Sự thật | Hệ quả cho thiết kế |
|---|---|---|
| 1 | Giá tài chính gần với bước ngẫu nhiên; tỷ lệ tín hiệu trên nhiễu rất thấp | Đặt kỳ vọng thực tế: IC 0.02–0.05 đã là tốt. Ưu tiên khung thời gian 1h–1 ngày, **tránh HFT** (2 người không cạnh tranh nổi về độ trễ) |
| 2 | Phí, spread, trượt giá và funding quyết định lời hay lỗ | Mô hình chi phí là **bắt buộc** trong mọi backtest. Phải kiểm tra lại với chi phí ×2 |
| 3 | Thử nhiều cấu hình sẽ chắc chắn tìm ra một cấu hình "đẹp" do may mắn | Ghi lại **mọi** thử nghiệm (kể cả thất bại). Dùng Deflated Sharpe Ratio và PBO. Giữ một tập **holdout khóa cứng** |
| 4 | LLM đã đọc tin tức và giá trong dữ liệu tiền huấn luyện | Backtest LLM chỉ có giá trị trên giai đoạn **sau knowledge cutoff** của mô hình (xem Glasserman & Lin 2023; Sarkar & Vafa 2024) |
| 5 | Thị trường đổi chế độ (regime): bull, bear, sideway, khủng hoảng | Kiểm định walk-forward qua nhiều chế độ. Tái huấn luyện định kỳ. Giám sát drift |
| 6 | Phần lớn trader cá nhân và bot bán lẻ thua lỗ | Live với vốn nhỏ, tăng vốn theo bậc thang dựa trên bằng chứng, có giới hạn lỗ cứng |
| 7 | Khung pháp lý về crypto và CFD tại Việt Nam đang thay đổi | **Tự kiểm tra** tính hợp pháp, nghĩa vụ thuế và điều khoản của sàn trước khi nạp tiền thật (đầu ra của GĐ0). Báo cáo này không phải tư vấn pháp lý |

---

## 3. Hướng nghiên cứu và thực hiện (Yêu cầu 3)

### 3.1 Thị trường và bài toán
- **Thị trường khởi đầu:** USDT-margined perpetual futures trên một sàn lớn (ví dụ Binance, Bybit hoặc OKX, chọn theo pháp lý và phí ở GĐ0). Universe ban đầu là **10–30 coin thanh khoản cao nhất**, loại stablecoin.
- **Khung thời gian:** quyết định mỗi **1h hoặc 4h**, dự báo cho chân trời **4h–24h**. Đủ chậm để chịu được độ trễ của LLM, đủ nhanh để có nhiều mẫu.
- **Đầu ra của hệ thống:** với mỗi tài sản tại mỗi thời điểm, một **vị thế mục tiêu** `w ∈ [-1, 1]` (âm là short) kèm độ bất định. Lớp rủi ro sẽ quy đổi `w` thành khối lượng thật.
- **Nhãn huấn luyện:** lợi nhuận tương lai đã chuẩn hóa theo biến động (vol-scaled forward return), hoặc **triple-barrier labels** (López de Prado), kèm **meta-labeling** để học "khi nào nên vào lệnh".

### 3.2 Năm nhánh nghiên cứu song song
Nhánh 0 (baseline) bắt buộc phải có trước. Các nhánh A–D cạnh tranh với nhau và với nhánh 0 trên **cùng dữ liệu, cùng backtester, cùng giai đoạn kiểm định**.

| Nhánh | Nội dung | Mô hình và công cụ tiêu biểu | Ưu | Nhược / rủi ro | Phụ trách gợi ý |
|---|---|---|---|---|---|
| **0. Baseline** | Chiến lược đơn giản, làm "thước đo" | Buy & hold BTC, time-series momentum, mean-reversion, funding carry, **LightGBM** trên đặc trưng kỹ thuật | Nhanh, dễ hiểu, thường khó đánh bại | Lợi thế có thể đã bị khai thác hết | B |
| **A. Time-series foundation model** | Dùng mô hình nền chuỗi thời gian, zero-shot rồi fine-tune | **Kronos** (mô hình riêng cho nến OHLCV, tiền huấn luyện trên hơn 12 tỷ nến từ hơn 45 sàn, có bản mini 4.1M đến large 499M), **Lag-Llama**, Chronos/Chronos-Bolt, TimesFM | Có sẵn trọng số, dự báo xác suất (phân phối) | Tối ưu theo sai số dự báo chứ không theo lợi nhuận. Có thể đã thấy dữ liệu test lúc tiền huấn luyện | A + B |
| **B. LLM đọc văn bản → đặc trưng** | LLM (đóng băng) trích xuất sentiment, sự kiện (hack, niêm yết, ETF, kiện tụng), độ bất ngờ của tin; đưa thành đặc trưng cho mô hình nhỏ | LLM mở cỡ 7–14B (họ Qwen, Llama…) chạy cục bộ hoặc API; FinBERT làm baseline văn bản | Rẻ, dễ kiểm định, tách bạch được "LLM có thêm giá trị không" | Look-ahead của LLM. Dấu thời gian tin tức phải chính xác | A |
| **C. Kiến trúc mới "văn bản → quyết định"** (ý tưởng của A) | Mô hình đa phương thức: bộ mã hóa chuỗi giá + bộ mã hóa văn bản (LLM + LoRA) → fusion → **decision head**; huấn luyện trực tiếp theo hàm lợi ích đã trừ phí; thử mục tiêu kiểu **JEPA** (dự đoán biểu diễn tương lai trong không gian ẩn thay vì dự đoán giá) | PyTorch, HF Transformers + PEFT (LoRA/QLoRA); tham khảo Time-LLM, Decision Transformer, LLM-JEPA | Có tiềm năng tạo khác biệt, có thể công bố | Đắt, dễ overfit, khó debug. Chỉ làm sau khi có kết quả Nhánh 0, A, B | A (chính), B (hạ tầng) |
| **D. Học tăng cường cho định cỡ và thực thi** (ý của B) | Agent RL nhận tín hiệu từ các nhánh trên cùng trạng thái danh mục, quyết định quy mô vị thế và thời điểm vào/ra để tối ưu lợi nhuận đã điều chỉnh rủi ro | Gymnasium env tự viết trên backtester, Stable-Baselines3 (PPO/SAC), FinRL làm tham khảo | Học được chi phí giao dịch và ràng buộc rủi ro | RL trên dữ liệu tài chính rất dễ overfit. Cần môi trường mô phỏng chi phí trung thực | B |

> **Nguyên tắc chọn nhánh:** nhánh nào không thắng baseline tốt nhất về **Sharpe ròng ngoài mẫu** (có ý nghĩa thống kê) sau 2 vòng thử nghiệm thì dừng và ghi kết luận "âm tính". Kết quả âm tính cũng là đầu ra có giá trị.

### 3.3 Kiến trúc đề xuất cho Nhánh C (bản nháp để A phản biện)

```mermaid
flowchart LR
    subgraph Inputs["Đầu vào tại thời điểm t (chỉ dữ liệu đã có trước t)"]
        P["Chuỗi OHLCV, funding,<br/>open interest (cửa sổ L nến)"]
        T["Tin tức / social<br/>có timestamp < t"]
        S["Trạng thái danh mục<br/>vị thế hiện tại, PnL"]
    end
    P --> PE["Price encoder<br/>(Kronos/patch transformer,<br/>đóng băng hoặc fine-tune)"]
    T --> TE["Text encoder<br/>(LLM + LoRA, pooling)"]
    PE --> F["Fusion<br/>(cross-attention / gated)"]
    TE --> F
    S --> F
    F --> DH["Decision head<br/>w ∈ [-1,1] + độ bất định"]
    F -. "loss phụ JEPA:<br/>dự đoán embedding tương lai" .-> J["Target encoder (EMA)"]
    DH --> R["Risk layer cố định<br/>(không học): giới hạn đòn bẩy,<br/>stop, giới hạn lỗ ngày"]
    R --> O["Lệnh"]
```

**Lộ trình huấn luyện Nhánh C (theo mức tăng dần độ khó):**
1. **C1. Supervised:** dự đoán forward return / nhãn triple-barrier, loss = cross-entropy hoặc quantile loss.
2. **C2. Mục tiêu theo lợi nhuận:** loss = −(lợi nhuận danh mục − phí × turnover) / độ biến động, tức Sharpe khả vi, tính trên batch theo thời gian.
3. **C3. Tiền huấn luyện tự giám sát kiểu JEPA** trên kho nến lớn rồi fine-tune C1/C2, so sánh với bản không tiền huấn luyện (ablation).
4. **C4 (tùy chọn). Tối ưu theo phần thưởng** (kiểu GRPO/DPO trên LLM, phần thưởng là PnL đã trừ phí), chỉ thử khi C1–C3 có tín hiệu thật.

**Ablation bắt buộc:** chỉ giá; chỉ văn bản; giá + văn bản; LLM đóng băng so với LoRA; có và không có loss JEPA. Nếu "giá + văn bản" không hơn "chỉ giá" thì phần LLM không đáng chi phí.

### 3.4 Nguồn lợi thế (edge) thực tế trong crypto để ưu tiên kiểm chứng
- **Time-series momentum / trend** theo nhiều khung thời gian (bằng chứng học thuật mạnh nhất, Moskowitz–Ooi–Pedersen 2012; Liu & Tsyvinski 2021 cho crypto).
- **Funding rate và basis:** funding cực đoan thường báo hiệu vị thế đông đúc dễ bị đảo chiều; carry trung lập thị trường.
- **Open interest và thanh lý:** cụm thanh lý tạo biến động có cấu trúc.
- **Phản ứng với tin tức/sự kiện:** niêm yết hoặc hủy niêm yết, hack, quyết định pháp lý, unlock token. **Đây là chỗ LLM có lợi thế tự nhiên.**
- **Cross-sectional:** xếp hạng coin theo đặc trưng rồi long mạnh / short yếu.

### 3.5 Dữ liệu cần có

| Loại | Nguồn gợi ý (kiểm tra license và giới hạn API trước khi dùng) | Ghi chú |
|---|---|---|
| OHLCV, aggTrades, funding, chỉ số OI | Binance Public Data (`data.binance.vision`), API công khai Bybit/OKX, thư viện **CCXT** | Miễn phí, lịch sử dài. Tải bulk, lưu parquet |
| Order book (tùy chọn, sau này) | Ghi trực tiếp qua websocket; Tardis.dev (trả phí) | Chỉ cần khi làm thực thi hoặc khung ngắn |
| Tin tức crypto | RSS của các trang tin lớn, GDELT, API tổng hợp tin (ví dụ CryptoPanic), dataset tin crypto trên Hugging Face | **Bắt buộc lưu `published_at` và `ingested_at`**, chỉ dùng `ingested_at` cho backtest |
| Social | Reddit, Telegram, X (API đắt) | Để GĐ7 |
| On-chain | Dune, nguồn miễn phí; Glassnode/CryptoQuant (trả phí) | Để GĐ7 |
| Vĩ mô | FRED (lãi suất, DXY…), lịch sự kiện kinh tế | Đặc trưng chế độ thị trường |
| Chỉ số tâm lý | Fear & Greed Index | Baseline đặc trưng tâm lý |

**Quy tắc dữ liệu:** point-in-time (chỉ dùng thông tin đã thực sự có tại thời điểm quyết định); giữ cả coin đã hủy niêm yết (chống survivorship bias); toàn bộ timestamp ở UTC; dữ liệu thô bất biến (raw là chỉ đọc), mọi biến đổi đều tái tạo được bằng code.

### 3.6 Phương pháp đánh giá (chống tự lừa mình)
- **Chia dữ liệu:** Train / Validation theo **walk-forward** với **purging và embargo** (bỏ các mẫu có nhãn chồng lấn thời gian). **Holdout cuối cùng (ví dụ 6 tháng gần nhất) bị khóa**, chỉ mở **một lần** ở GĐ4.
- **LLM:** giai đoạn test phải nằm **sau knowledge cutoff** của mọi LLM được dùng. Ghi rõ cutoff trong experiment card.
- **Chỉ số dự báo:** IC, Rank IC (Spearman), hit rate, Brier/CRPS (cho dự báo xác suất), MSE/MAE (dùng lại `error_metrics.py`).
- **Chỉ số giao dịch (luôn tính sau phí):** CAGR, độ biến động, **Sharpe**, Sortino, Calmar, **Max Drawdown**, thời gian hồi phục drawdown, turnover, profit factor, phân bố lợi nhuận từng lệnh, tương quan với BTC.
- **Kiểm định thống kê:** **Deflated Sharpe Ratio** (Bailey & López de Prado 2014) có tính số lần thử; **PBO** (Probability of Backtest Overfitting, CSCV); bootstrap khối (block bootstrap) để lấy khoảng tin cậy của Sharpe.
- **Stress test:** chi phí ×2, độ trễ thực thi +1 nến, bỏ 10% tín hiệu ngẫu nhiên, chạy riêng theo từng chế độ thị trường, các sự kiện lớn (sập LUNA 05/2022, FTX 11/2022, …).

### 3.7 Kiến trúc hệ thống vận hành (mục tiêu GĐ5–6)

```mermaid
flowchart TD
    EX["Sàn (REST + WebSocket)"] --> ING["Ingestion<br/>giá, funding, OI, tin tức"]
    ING --> ST["Lưu trữ<br/>parquet + DuckDB / Postgres"]
    ST --> FE["Feature pipeline<br/>(cùng code với backtest)"]
    FE --> INF["Model inference<br/>(phiên bản mô hình cố định)"]
    INF --> SIG["Signal: w mục tiêu + độ bất định"]
    SIG --> RISK["Risk engine (luật cứng)<br/>đòn bẩy, giới hạn vị thế,<br/>lỗ ngày, drawdown"]
    RISK --> OMS["Execution / OMS<br/>lệnh limit/market, retry, đối soát"]
    OMS --> EX
    OMS --> LOG["Log lệnh, fill, PnL"]
    LOG --> MON["Giám sát + cảnh báo Telegram<br/>drift, lệch backtest, lỗi API"]
    MON --> KS["KILL SWITCH<br/>đóng vị thế, dừng bot"]
    KS --> OMS
```

**Nguyên tắc vận hành:**
- **Cùng một code** cho đặc trưng và tín hiệu ở cả backtest lẫn live, để tránh lệch do triển khai hai lần. Có thể dùng framework có backtest/live parity như NautilusTrader, hoặc tự viết với một interface chung.
- **API key:** chỉ có quyền trade, **tắt quyền rút tiền**, bật IP whitelist, dùng sub-account riêng cho bot.
- **Risk engine là luật cứng, không học**, và mô hình không có quyền ghi đè. Thay đổi giới hạn rủi ro phải được **cả hai người** duyệt.

### 3.8 Tech stack gợi ý (chốt ở GĐ0, kiểm tra tương thích phiên bản trước khi cài)
| Lớp | Lựa chọn |
|---|---|
| Ngôn ngữ | Python, chọn phiên bản mà PyTorch, bitsandbytes và vLLM đều hỗ trợ ổn định (kiểm tra ở GĐ0; repo cũ dùng 3.14 có thể chưa phù hợp cho stack ML) |
| Dữ liệu | Polars hoặc pandas, Parquet, DuckDB; CCXT cho API sàn |
| ML | PyTorch, HF Transformers, PEFT, LightGBM, scikit-learn |
| Thử nghiệm | **MLflow** (tự host, miễn phí) hoặc Weights & Biases; cấu hình bằng YAML |
| Backtest | Tự viết bản vectorized (nhanh, cho nghiên cứu) + event-driven (sát thực tế, cho kiểm định cuối) |
| Test | pytest (bắt buộc cho data, backtester, risk) |
| Vận hành | Docker, VPS gần máy chủ sàn, scheduler (cron/Prefect), cảnh báo qua Telegram bot |
| GPU | Kaggle/Colab cho thử nhanh; thuê GPU theo giờ (24–48GB VRAM) cho QLoRA 7–14B |

---

## 4. Quy trình nghiên cứu (Yêu cầu 1)

### 4.1 Vòng lặp nghiên cứu chuẩn (áp dụng cho mọi ý tưởng)

```mermaid
flowchart TD
    I["1. Ý tưởng"] --> H["2. Viết Hypothesis Card<br/>(cơ chế kinh tế: vì sao edge tồn tại?)"]
    H --> D["3. Kiểm tra dữ liệu<br/>có đủ, point-in-time chưa?"]
    D --> Q["4. Phân tích nhanh<br/>IC, biểu đồ, thống kê mô tả"]
    Q -->|"không có tín hiệu"| K["Ghi kết luận âm tính → lưu trữ"]
    Q -->|"có tín hiệu"| E["5. Thử nghiệm chuẩn<br/>Experiment Card + MLflow run"]
    E --> W["6. Walk-forward + chi phí + DSR/PBO"]
    W -->|"không qua ngưỡng"| K
    W -->|"qua ngưỡng"| R["7. Review chéo<br/>người kia cố gắng 'phá' kết quả"]
    R -->|"tìm ra lỗi"| E
    R -->|"đứng vững"| C["8. Ứng viên chiến lược → GĐ4/GĐ5"]
```

### 4.2 Quy tắc bắt buộc của quy trình
1. **Giả thuyết trước, dữ liệu sau.** Không "đào dữ liệu" mù quáng. Mỗi ý tưởng phải trả lời được: *ai đang trả tiền cho mình, và vì sao lợi thế này chưa bị khai thác hết?*
2. **Mỗi thử nghiệm có một ID** (`EXP-YYYYMMDD-NN`), một Experiment Card và một MLflow run. Ghi cả thử nghiệm thất bại, vì số lần thử là đầu vào của Deflated Sharpe Ratio.
3. **Seed cố định, config lưu cùng kết quả, commit hash ghi vào run.** Kết quả phải tái tạo lại được bằng một lệnh.
4. **Không nhìn holdout** cho đến GĐ4. Ai vi phạm thì holdout đó coi như "đã bẩn" và phải lấy giai đoạn mới.
5. **Review chéo (red team):** người không làm thử nghiệm đóng vai phản biện, kiểm tra rò rỉ, chi phí, cách chia dữ liệu.
6. **Đọc có mục tiêu:** mỗi tuần mỗi người đọc 1–2 paper hoặc chương sách, ghi chú vào `research/literature/` theo mẫu (vấn đề, phương pháp, kết quả, áp dụng được gì, nghi ngờ gì).

### 4.3 Mẫu Hypothesis Card (`research/hypotheses/H-NNN.md`)
```markdown
# H-NNN: <tên ngắn>
- Người đề xuất / ngày:
- Giả thuyết (1 câu, kiểm chứng được):
- Cơ chế kinh tế / hành vi (vì sao edge tồn tại):
- Dữ liệu cần: | Point-in-time? | Có sẵn?
- Tín hiệu/đặc trưng đề xuất:
- Chân trời dự báo, tần suất quyết định:
- Tiêu chí bác bỏ (trước khi chạy!): ví dụ "Rank IC < 0.01 trên validation"
- Trạng thái: Đề xuất | Đang thử | Bác bỏ | Ứng viên
```

### 4.4 Mẫu Experiment Card (`research/experiments/EXP-YYYYMMDD-NN.md`)
```markdown
# EXP-YYYYMMDD-NN  (liên kết H-NNN)
- Mục tiêu:
- Dữ liệu: universe, khung thời gian, giai đoạn train/val/test, phiên bản dataset
- Mô hình + config (đường dẫn file config), commit hash, seed
- LLM dùng (nếu có) + knowledge cutoff; test có nằm sau cutoff không?
- Mô hình chi phí: phí maker/taker, slippage, funding
- Kết quả: IC, Sharpe ròng, MaxDD, turnover, DSR, (PBO)
- So với baseline tốt nhất:
- Kết luận + bước tiếp theo:
- Reviewer + nhận xét phản biện:
```

---

## 5. Lộ trình giai đoạn và đầu ra cần đạt (Yêu cầu 2)

> Các ngưỡng định lượng dưới đây là **đề xuất ban đầu**. Hai người chốt lại ở GĐ0 và **không nới lỏng sau khi đã thấy kết quả**.

### GĐ0. Nền tảng và định hướng (tuần 1–2)
| Công việc | Đầu ra (deliverable) |
|---|---|
| Thống nhất mục tiêu, vai trò, thời gian cam kết | `docs/PROJECT_CHARTER.md` |
| A xác nhận "laya"/"jev" là mô hình nào; đọc Lag-Llama, Kronos, JEPA/LLM-JEPA, Time-LLM | 4–6 ghi chú paper trong `research/literature/` |
| Kiểm tra pháp lý, thuế, chọn sàn (phí, API, testnet, có cho người dùng Việt Nam không) | `docs/decisions/ADR-001-market-exchange.md` |
| Chốt khung thời gian, universe, tech stack, phiên bản Python | `ADR-002-timeframe-universe.md`, `ADR-003-tech-stack.md` |
| Tạo repo, cấu trúc thư mục (Mục 6), `GEMINI.md` + `CLAUDE.md`, CI chạy pytest | Repo skeleton, CI xanh |
| Chốt ngưỡng của mọi gate và chính sách rủi ro | `docs/RISK_POLICY.md` (bản nháp) |

**Gate 0:** cả hai ký duyệt charter + 3 ADR; repo chạy được `pytest` (dù mới chỉ có test mẫu).

### GĐ1. Hạ tầng dữ liệu (tuần 3–5)
| Công việc | Đầu ra |
|---|---|
| Tải OHLCV (1m → resample 1h/4h), funding, OI cho universe từ 2019 hoặc sớm nhất có thể | `data/raw/` (bất biến) + script tải lại được |
| Pipeline làm sạch: gap, trùng lặp, outlier, coin hủy niêm yết | `src/data/` + test |
| Thu thập tin tức có dấu thời gian, khử trùng lặp, gắn coin liên quan | Bảng `news` với `published_at`, `ingested_at`, `source`, `tickers` |
| Báo cáo chất lượng dữ liệu | `reports/data_quality_v1.md` (độ phủ, % thiếu, độ trễ tin) |
| Data catalog | `docs/DATA_CATALOG.md` (nguồn, schema, license, tần suất cập nhật) |

**Gate 1:** dữ liệu tái tạo được từ đầu bằng một lệnh; test kiểm tra không có timestamp tương lai và không trùng lặp; độ phủ trên 99% cho universe chính.

### GĐ2. Backtester và baseline (tuần 5–8)
| Công việc | Đầu ra |
|---|---|
| Backtester vectorized: chi phí maker/taker, slippage theo thanh khoản, funding, độ trễ 1 nến | `src/backtest/` + test với **đáp án biết trước** (chuỗi tổng hợp) |
| Bộ chỉ số (Mục 3.6) + Deflated Sharpe + bootstrap | `src/evaluation/` (mở rộng từ `error_metrics.py`) |
| Walk-forward với purging/embargo | `src/evaluation/splits.py` + test |
| 4–6 baseline: buy & hold, TSMOM, mean-reversion, funding carry, LightGBM | `reports/baseline_scoreboard.md` |
| Thiết lập MLflow, mẫu Experiment Card | MLflow chạy được, có ít nhất 10 run baseline |

**Gate 2:** backtester khớp kết quả tính tay trên ít nhất 3 kịch bản tổng hợp; có bảng điểm baseline sau phí; **xác định được "baseline cần đánh bại"**.

### GĐ3. Nghiên cứu mô hình (tuần 8–15)
| Tuần | Nhánh | Đầu ra |
|---|---|---|
| 8–10 | A: Kronos / Lag-Llama / Chronos **zero-shot** → chuyển dự báo thành tín hiệu → backtest | `reports/branchA_zeroshot.md` |
| 8–11 | B: LLM trích xuất sentiment/sự kiện từ tin → đặc trưng → LightGBM | `reports/branchB_text_features.md` + kiểm tra look-ahead |
| 10–12 | A: fine-tune TSFM tốt nhất trên dữ liệu crypto | `reports/branchA_finetune.md` |
| 11–15 | C: prototype kiến trúc fusion (C1 → C2 → C3) + ablation | `reports/branchC_architecture_v1.md`, code trong `src/models/decision/` |
| 13–15 | D: RL sizing trên tín hiệu tốt nhất hiện có | `reports/branchD_rl_sizing.md` |
| 15 | Tổng hợp | `reports/research_summary_v1.md`: bảng so sánh mọi nhánh với baseline, khuyến nghị chọn 1–2 ứng viên |

**Gate 3 (đề xuất):** ít nhất một ứng viên đạt, trên dữ liệu validation walk-forward (chưa đụng holdout):
- Sharpe ròng (sau phí) **lớn hơn Sharpe baseline tốt nhất + 0.3** và **lớn hơn 1.0** theo năm.
- Deflated Sharpe Ratio **> 0.95** (đã tính tổng số thử nghiệm).
- Max Drawdown **< 25%** ở mức rủi ro mục tiêu; vẫn có lãi khi chi phí ×2.
- Kết quả không đến từ 1–2 coin hay 1–2 tháng duy nhất.

Không đạt thì quay lại GĐ2/GĐ3 với giả thuyết mới, **tối đa 2 vòng**. Sau đó cả hai họp đánh giá lại hướng đi (ví dụ đổi khung thời gian, đổi loại edge).

### GĐ4. Kiểm định bền vững và đóng gói chiến lược (tuần 15–18)
| Công việc | Đầu ra |
|---|---|
| Mở holdout **một lần duy nhất** | `reports/holdout_result.md` (ghi nguyên trạng, không tinh chỉnh) |
| PBO, stress test (Mục 3.6), phân tích theo chế độ thị trường | `reports/robustness_v1.md` |
| Backtest event-driven để đối chiếu với bản vectorized | Chênh lệch PnL < 10% |
| Định cỡ vị thế (vol targeting, Kelly phân số), giới hạn rủi ro | `docs/STRATEGY_SPEC_<name>.md` + `docs/RISK_POLICY.md` v1 |
| Ước lượng capacity (vốn tối đa trước khi trượt giá ăn hết lợi thế) | Mục capacity trong strategy spec |

**Gate 4:** holdout Sharpe ròng > 50% Sharpe validation và vẫn dương; PBO < 0.3; strategy spec + risk policy được cả hai ký duyệt.

### GĐ5. Hệ thống vận hành và paper trading (tuần 18–26)
| Công việc | Đầu ra |
|---|---|
| Xây pipeline live (Mục 3.7): ingestion, inference, risk engine, OMS, đối soát | `src/live/` + test tích hợp trên testnet |
| Giám sát, cảnh báo Telegram, dashboard PnL, kill switch (thủ công + tự động) | `docs/RUNBOOK.md` (xử lý sự cố: mất kết nối, lệnh treo, sàn bảo trì) |
| Chạy **paper/testnet tối thiểu 6–8 tuần** | `reports/paper_trading_weekly/` (báo cáo tuần) |
| So sánh live và backtest cùng giai đoạn | `reports/live_vs_backtest.md` |

**Gate 5:** hệ thống chạy liên tục 4 tuần không lỗi nghiêm trọng; tracking error giữa paper và backtest cùng kỳ nằm trong ngưỡng (ví dụ tương quan lợi nhuận ngày > 0.8); kill switch đã được diễn tập.

### GĐ6. Live với vốn nhỏ (từ tuần 26)
- **Bậc 1:** vốn bằng số tiền chấp nhận mất hoàn toàn, đòn bẩy ≤ 2x, chạy ≥ 8 tuần.
- **Tăng bậc** (ví dụ ×2 vốn) chỉ khi: sau phí vẫn dương, drawdown trong ngưỡng, không vi phạm risk policy, live khớp backtest.
- **Hạ bậc hoặc dừng ngay** khi: lỗ ngày vượt giới hạn, drawdown vượt ngưỡng dừng (ví dụ 15%), hoặc hành vi bất thường.
- **Đầu ra:** `reports/live_monthly/`, nhật ký quyết định tăng/giảm vốn trong `docs/decisions/`.

### GĐ7. Mở rộng (sau khi GĐ6 ổn định ≥ 3 tháng)
- Thêm chiến lược ít tương quan; phân bổ vốn ở cấp danh mục.
- Thêm sàn, dữ liệu on-chain/social, order book.
- CFD (vàng, chỉ số, FX) qua broker có API (MT5/cTrader), thẩm định kỹ broker.
- Tái huấn luyện tự động theo lịch kèm cổng kiểm định tự động (mô hình mới phải thắng mô hình đang chạy trên dữ liệu gần nhất mới được deploy).
- Nếu Nhánh C có kết quả tốt: viết paper hoặc báo cáo kỹ thuật.

### Tổng hợp đầu ra theo giai đoạn
| GĐ | Thời gian | Đầu ra chính | Gate |
|---|---|---|---|
| 0 | T1–2 | Charter, 3 ADR, repo + GEMINI.md, ghi chú paper | Ký duyệt + CI xanh |
| 1 | T3–5 | Kho dữ liệu point-in-time, data catalog, báo cáo chất lượng | Tái tạo được, test leakage pass |
| 2 | T5–8 | Backtester có test, bảng điểm baseline | Backtester đúng, có baseline mục tiêu |
| 3 | T8–15 | Báo cáo 4 nhánh, research summary | Ứng viên thắng baseline có ý nghĩa thống kê |
| 4 | T15–18 | Kết quả holdout, robustness, strategy spec, risk policy | Holdout đứng vững, PBO thấp |
| 5 | T18–26 | Hệ thống live, runbook, báo cáo paper trading | Ổn định, khớp backtest |
| 6 | T26+ | Báo cáo live hàng tháng | Bậc thang vốn |
| 7 | — | Danh mục đa chiến lược, CFD | — |

---

## 6. Cấu trúc tổng quan để quản lý dự án (Yêu cầu 5)

### 6.1 Cấu trúc repo đề xuất
```text
decision-trader/
├── GEMINI.md                  # Luật cho AI agent (nguồn chuẩn)
├── CLAUDE.md                  # 1 dòng: @GEMINI.md (import)
├── README.md                  # Cài đặt, lệnh chạy nhanh
├── pyproject.toml             # Dependencies (khóa phiên bản)
├── .env.example               # Tên biến môi trường, KHÔNG có giá trị thật
├── configs/                   # YAML: data, features, models, backtest, live
│   ├── data/  ├── model/  ├── backtest/  └── live/
├── data/                      # (gitignored) raw/ interim/ processed/ (raw bất biến)
├── src/
│   ├── data/                  # tải, làm sạch, lưu trữ, news ingestion
│   ├── features/              # đặc trưng giá, funding, văn bản (dùng chung backtest + live)
│   ├── labels/                # forward return, triple-barrier, meta-label
│   ├── models/
│   │   ├── baselines/         # momentum, mean-rev, LightGBM
│   │   ├── tsfm/              # Kronos, Lag-Llama, Chronos wrappers
│   │   ├── text/              # LLM trích xuất đặc trưng văn bản
│   │   ├── decision/          # Nhánh C: fusion + decision head
│   │   └── rl/                # Nhánh D
│   ├── backtest/              # vectorized + event-driven, mô hình chi phí
│   ├── evaluation/            # metrics, splits (purged walk-forward), DSR, PBO
│   ├── risk/                  # luật rủi ro cứng
│   └── live/                  # ingestion live, inference, OMS, monitoring, kill switch
├── tests/                     # pytest: data/ backtest/ evaluation/ risk/ live/
├── notebooks/                 # khám phá nhanh, đặt tên NN_<người>_<chủ đề>.ipynb
├── research/
│   ├── literature/            # ghi chú paper
│   ├── hypotheses/            # H-NNN.md
│   └── experiments/           # EXP-YYYYMMDD-NN.md
├── reports/                   # báo cáo theo giai đoạn (đầu ra của gate)
├── docs/
│   ├── PROJECT_CHARTER.md  ├── DATA_CATALOG.md  ├── RISK_POLICY.md
│   ├── RUNBOOK.md          ├── STRATEGY_SPEC_*.md
│   └── decisions/             # ADR-NNN-*.md (quyết định kiến trúc/vận hành)
├── scripts/                   # entry point: download_data, run_backtest, train, ...
└── docker/                    # Dockerfile cho live
```

**Quy ước quan trọng:**
- Notebook chỉ để khám phá. Code dùng lại được phải chuyển vào `src/` kèm test.
- `data/`, `mlruns/`, checkpoint mô hình, `.env` đều nằm trong `.gitignore`. Checkpoint lớn lưu ở cloud storage hoặc HF Hub (private).
- Mọi kết quả trong `reports/` phải trỏ được về Experiment ID và commit hash.

### 6.2 Công cụ quản lý
| Nhu cầu | Công cụ |
|---|---|
| Quản lý công việc | **GitHub Projects** (Kanban: Backlog → Todo → In progress → Review → Done), mỗi giai đoạn là một Milestone |
| Loại issue | Template: `Hypothesis`, `Experiment`, `Data`, `Bug`, `Infra`, `Decision` |
| Theo dõi thử nghiệm | MLflow (tham số, chỉ số, artifact, commit hash) |
| Quyết định | ADR trong `docs/decisions/`, không quyết định quan trọng nào chỉ nằm trong tin nhắn chat |
| Tài liệu tri thức | `research/` (ghi chú paper, giả thuyết, thử nghiệm) |
| Giao tiếp | Nhóm chat cho trao đổi nhanh; kênh riêng cho cảnh báo bot (GĐ5+) |

### 6.3 Phân vai (gợi ý theo đoạn hội thoại)
| Vai trò | A | B |
|---|---|---|
| Kiến trúc LLM / Nhánh B, C | **Chính** | Hỗ trợ, review |
| Dữ liệu, backtester, evaluation | Review | **Chính** |
| Baseline, Nhánh A | Cùng làm | Cùng làm |
| RL (Nhánh D) | Review | **Chính** |
| Risk policy, live system | Cùng duyệt | **Chính** |
| Red team (phản biện kết quả) | Phản biện kết quả của B | Phản biện kết quả của A |

### 6.4 Nhịp làm việc
- **Hằng ngày (bất đồng bộ):** cập nhật issue và ghi research log ngắn.
- **Hằng tuần (60 phút):** review thử nghiệm của tuần (mỗi người 15 phút), phản biện chéo, chọn việc tuần tới.
- **Cuối mỗi giai đoạn:** họp gate review theo tiêu chí ở Mục 5; ghi biên bản Qua/Không qua vào `docs/decisions/`.
- **Từ GĐ6, hằng tháng:** review PnL, quyết định tăng hoặc giảm bậc vốn.

### 6.5 Quy trình Git
- `main` được bảo vệ, chỉ merge qua Pull Request có **review của người còn lại** và CI xanh.
- Nhánh: `feat/<tên>`, `exp/<EXP-ID>`, `fix/<tên>`. Commit theo dạng `feat:`, `fix:`, `exp:`, `docs:`.
- Không commit dữ liệu, checkpoint hay secret. Quét secret trước mỗi commit.

### 6.6 Definition of Done (DoD)
- **Code:** có test (bắt buộc với `data/`, `backtest/`, `evaluation/`, `risk/`, `live/`), CI xanh, có review.
- **Thử nghiệm:** có Experiment Card, MLflow run, tái tạo được bằng một lệnh, đã được phản biện.
- **Giai đoạn:** đủ mọi deliverable ở Mục 5 và có biên bản gate.

### 6.7 Sổ đăng ký rủi ro (risk register) ban đầu
| Rủi ro | Khả năng | Tác động | Giảm thiểu |
|---|---|---|---|
| Look-ahead / leakage trong backtest | Cao | Rất cao | Test leakage tự động, purged CV, review chéo, chỉ dùng `ingested_at` |
| LLM thuộc dữ liệu test | Cao | Cao | Test sau knowledge cutoff, ưu tiên mô hình có cutoff rõ |
| Overfit do thử nhiều | Cao | Cao | Ghi mọi thử nghiệm, DSR, PBO, holdout khóa |
| Chi phí/trượt giá bị đánh giá thấp | Trung bình | Cao | Chi phí ×2 stress test, so sánh paper và backtest |
| Lỗi vận hành (bug lệnh, mất kết nối) | Trung bình | Rất cao | Testnet, giới hạn cứng, kill switch, runbook, đối soát |
| Sàn sập, phá sản hoặc chặn người dùng | Thấp–TB | Rất cao | Chỉ để trên sàn số vốn đang dùng, đa dạng sàn ở GĐ7 |
| Pháp lý / thuế | Trung bình | Cao | Kiểm tra ở GĐ0, cập nhật định kỳ |
| Hết động lực / thời gian (dự án dài) | Trung bình | Cao | Gate rõ ràng, thắng nhỏ sớm (baseline), nhịp tuần cố định |
| Chi phí GPU vượt ngân sách | Trung bình | Trung bình | Bắt đầu bằng mô hình nhỏ (Kronos-mini/small), QLoRA, đặt trần chi tiêu tháng |

---

## 7. Tài liệu `GEMINI.md` / `CLAUDE.md` (Yêu cầu 4)

### 7.1 Cách dùng chung cho cả Gemini và Claude
- **`GEMINI.md` là nguồn chuẩn duy nhất** (Gemini CLI và Antigravity tự đọc file này ở gốc repo).
- **`CLAUDE.md`** chỉ chứa một dòng import để Claude Code nạp cùng nội dung:
  ```markdown
  @GEMINI.md
  ```
- Nếu công cụ nào không hỗ trợ import, sao chép nguyên nội dung `GEMINI.md` sang (và thêm vào CI một bước kiểm tra hai file giống nhau). Có thể tạo thêm `AGENTS.md` cùng nội dung cho các agent khác.
- Giữ file **dưới khoảng 150 dòng**. Chi tiết dài đặt trong `docs/` và chỉ dẫn link, để agent không phình ngữ cảnh.

### 7.2 Bản nháp nội dung `GEMINI.md`

````markdown
# GEMINI.md — decision-trader (AI agent instructions; CLAUDE.md imports this file)

## 1. Project in one paragraph
Research + production system that turns market data (OHLCV, funding, open interest) and
timestamped text (news/social) into trading DECISIONS (target position w in [-1, 1] with
uncertainty) for crypto USDT perpetual futures (CFD later). Success = positive
out-of-sample PnL AFTER costs, not forecast accuracy. Two-person team; phase plan and gates
live in `texts/bao_cao_ke_hoach_ban_dau.md` (original plan) and `docs/`.

## 2. Hard rules (never violate; ask the humans instead)
1. NEVER place, modify or cancel real orders, and never run anything under `src/live/`
   against a real (non-testnet) account. Live actions are human-only.
2. NEVER read, print, log or commit secrets (`.env*`, API keys, tokens). Use `.env.example`
   for key NAMES only. Exchange keys must be trade-only, withdrawals disabled.
3. NEVER change `docs/RISK_POLICY.md`, `configs/live/` or `src/risk/` limits without an
   explicit human request naming the change.
4. NEVER look at or evaluate on the locked holdout period (see `configs/data/splits.yaml`,
   key `holdout`) unless a human explicitly says "open holdout".
5. NO look-ahead: features at time t may only use data with timestamp < t. For text use
   `ingested_at`, never `published_at`. Labels are built only in `src/labels/`.
6. NO result without costs: every backtest includes fees, slippage, funding and >= 1 bar
   execution delay (defaults in `configs/backtest/costs.yaml`).
7. LLM experiments must state the model's knowledge cutoff; test periods must be after it.
8. Never weaken/skip tests, hardcode expected outputs, or silence errors to get green CI.

## 3. Repository map
- `src/data` download/clean/store | `src/features` shared by backtest AND live
- `src/labels` targets | `src/models/{baselines,tsfm,text,decision,rl}`
- `src/backtest` engines + cost model | `src/evaluation` metrics, purged walk-forward, DSR, PBO
- `src/risk` hard risk rules (not learned) | `src/live` production loop (human-run only)
- `configs/` YAML configs | `research/` hypotheses, experiments, literature notes
- `reports/` phase deliverables | `docs/decisions/` ADRs | `data/` gitignored, `data/raw` read-only

## 4. Commands
- Install: `pip install -e ".[dev]"`  (Python version: see `pyproject.toml`)
- Tests: `pytest -q`   (must pass before any PR)
- Lint/format: `ruff check . && ruff format --check .`
- Data: `python -m scripts.download_data --config configs/data/<name>.yaml`
- Backtest: `python -m scripts.run_backtest --config configs/backtest/<name>.yaml`
- Train: `python -m scripts.train --config configs/model/<name>.yaml`
(Update this section whenever an entry point changes.)

## 5. Experiment protocol
- Every experiment has an ID `EXP-YYYYMMDD-NN`, a card in `research/experiments/` (copy the
  template), an MLflow run with config + git commit hash + seed.
- Log failed experiments too (needed for Deflated Sharpe Ratio trial count).
- Always compare against the current best baseline listed in `reports/baseline_scoreboard.md`.
- Report: IC/RankIC, net Sharpe, Sortino, MaxDD, turnover, DSR; plus cost x2 stress result.
- Notebooks are for exploration only; reusable code goes to `src/` with tests.

## 6. Coding conventions
- Python, type hints, small pure functions; config via YAML, no magic numbers in code.
- All timestamps UTC, pandas/polars with explicit tz. Prices as float64; sizes respect
  exchange lot/tick rules (`src/live/exchange_rules.py`).
- Same feature code path for research and live; no duplicated feature logic.
- Tests required for changes in `data/`, `features/`, `labels/`, `backtest/`, `evaluation/`,
  `risk/`, `live/`. Use synthetic series with known answers for backtest tests.
- Keep diffs minimal; ask before adding dependencies or changing public interfaces/schemas.

## 7. When to stop and ask the humans
- Any hard rule above would be touched.
- A result looks "too good" (e.g. net Sharpe > 3, hit rate > 60% on 1h bars): suspect leakage,
  report it, do not celebrate.
- Data source license/terms unclear, or a paid API/GPU spend is needed.
- 3 failed attempts on the same bug.

## 8. Reporting format (end of every task)
What changed (files) | How verified (exact command + result) | Status: Verified /
Partially verified / Not verified | Risks and open questions.

## 9. Glossary
IC: correlation of signal and forward return | DSR: Deflated Sharpe Ratio |
PBO: Probability of Backtest Overfitting | Purging/embargo: removing overlapping samples
between train and test | TSFM: time-series foundation model | Holdout: final untouched test.
````

---

## 8. Danh sách đọc theo thứ tự ưu tiên

**Nền tảng phương pháp (bắt buộc cả hai, GĐ0–2)**
1. Marcos López de Prado: *Advances in Financial Machine Learning* (2018). Các chương labeling (triple-barrier, meta-labeling), purged CV, backtest overfitting.
2. Stefan Jansen: *Machine Learning for Algorithmic Trading* (2nd ed.), phần pipeline và đánh giá thực hành.
3. Bailey & López de Prado: *The Deflated Sharpe Ratio* (2014); Bailey, Borwein, López de Prado, Zhu: *The Probability of Backtest Overfitting* (2016).
4. Moskowitz, Ooi, Pedersen: *Time Series Momentum* (2012); Liu & Tsyvinski: *Risks and Returns of Cryptocurrency* (RFS 2021).
5. Ernest Chan: *Quantitative Trading* / *Algorithmic Trading*, phần thực thi và quản trị rủi ro thực tế.

**Mô hình nền chuỗi thời gian (Nhánh A)**
6. Rasul và cs.: *Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting* (2023/2024).
7. *Kronos: A Foundation Model for the Language of Financial Markets* (2025), mã nguồn và trọng số trên GitHub/Hugging Face.
8. Ansari và cs.: *Chronos* (2024); Das và cs.: *TimesFM* (2024).

**LLM cho tài chính và quyết định (Nhánh B, C)**
9. Lopez-Lira & Tang: *Can ChatGPT Forecast Stock Price Movements?* (2023).
10. Glasserman & Lin: *Assessing Look-Ahead Bias in Stock Return Predictions Generated by GPT Sentiment Analysis* (2023); Sarkar & Vafa: *Lookahead Bias in Pretrained Language Models* (2024). **Bắt buộc đọc trước khi backtest LLM.**
11. Jin và cs.: *Time-LLM: Time Series Forecasting by Reprogramming LLMs* (ICLR 2024); Tan và cs.: *Are Language Models Actually Useful for Time Series Forecasting?* (NeurIPS 2024). Đọc cặp này để thấy cả hai phía.
12. Chen và cs.: *Decision Transformer* (2021), nền tảng cho ý tưởng "chuỗi → hành động".
13. Assran và cs.: *I-JEPA* (2023); Huang, LeCun, Balestriero: *LLM-JEPA* (2025). Phục vụ ý tưởng "jev" của A.
14. Yang và cs.: *FinGPT* (2023); Xiao và cs.: *TradingAgents* (2024); các benchmark agent giao dịch live (ví dụ Agent Market Arena). Tham khảo để biết người khác đã làm gì và thất bại ở đâu.

**RL (Nhánh D)**
15. Tài liệu FinRL (AI4Finance); Sutton & Barto (các chương policy gradient) nếu chưa vững nền tảng.

> Các tên paper và năm ở trên được ghi theo hiểu biết hiện có và kết quả tìm kiếm nhanh. Cần kiểm tra lại đường dẫn arXiv chính xác khi lập ghi chú ở GĐ0.

---

## 9. Việc cần làm ngay (tuần đầu tiên)

| # | Việc | Người |
|---|---|---|
| 1 | Đọc báo cáo này, đánh dấu chỗ không đồng ý; họp 60 phút để chốt | A + B |
| 2 | Xác nhận "laya" và "jev" là mô hình/paper nào, gửi link | A |
| 3 | Kiểm tra pháp lý, thuế, sàn khả dụng cho người dùng Việt Nam; so sánh phí và API/testnet | B |
| 4 | Tạo repo mới theo Mục 6.1, thêm `GEMINI.md`, `CLAUDE.md`, `.gitignore`, CI pytest | B |
| 5 | Đọc López de Prado (chương 3, 7, 11–12) + Kronos + Lag-Llama, viết ghi chú | A + B |
| 6 | Viết 3 Hypothesis Card đầu tiên (gợi ý: TSMOM đa khung, funding cực đoan đảo chiều, phản ứng sau tin niêm yết/hack) | A + B |

### Câu hỏi mở cần hai người quyết định
1. "laya"/"jev" chính xác là gì? (ảnh hưởng ưu tiên Nhánh A/C)
2. Chọn sàn nào, và có tham gia CFD sớm hay không?
3. Thời gian cam kết thật mỗi tuần, ngân sách GPU/dữ liệu mỗi tháng, vốn bậc 1 là bao nhiêu?
4. Khung quyết định 1h hay 4h? (ảnh hưởng dữ liệu, chi phí, độ trễ LLM chấp nhận được)
5. Dự án hướng tới tự giao dịch, hay sau này thương mại hóa / gọi vốn? (ảnh hưởng mức chuẩn hóa tài liệu và pháp lý)

---

*Tuyên bố: Đây là kế hoạch nghiên cứu và kỹ thuật, không phải lời khuyên đầu tư hay tư vấn pháp lý. Giao dịch có đòn bẩy có thể mất toàn bộ vốn.*
