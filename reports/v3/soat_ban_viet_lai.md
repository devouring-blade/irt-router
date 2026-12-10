# Soát bản viết lại (`data/benchmark/requests_rewritten.jsonl`)

Ngày: 2026-12-09. Soát 3.865 câu, 40 nguồn: đọc 2–3 câu mỗi nguồn (gốc và viết lại), rồi kiểm tự động trên toàn bộ.

> **Cập nhật:** sau khi siết phép kiểm, danh sách cần sửa là **648 câu**: 510 trắc nghiệm mất hết lựa chọn, 70 mất một phần, 68 code mất ví dụ. Phép kiểm cũ bỏ sót hai loại: lựa chọn ngắn như `$3$` (con số tình cờ có trong đề), và ví dụ code viết dạng "returns". Danh sách và các lô ở `data/v3_rewrite_fix/`. Các con số dưới đây là của lần soát đầu.
>
> Ngoài danh sách này còn 57 câu liquid_extract giữ nhãn khuôn `Tài liệu:` / `Document:`. Đây là dấu vân tay nhẹ, chưa đưa vào danh sách sửa.

> **Đã sửa (2026-12-09):** 4 agent viết lại 648 câu từ câu gốc. `check.py all` báo OK cả 22 lô, có 175 cảnh báo, đa số là câu hỏi được diễn đạt lại. Đã gộp vào `requests_rewritten.jsonl` bằng `merge.py --apply`. Đã bỏ dòng nhãn `Tài liệu:` / `Document:` ở 57 câu liquid_extract và sửa câu dịch `biendoi_0672`. Quét lại toàn bộ 3.865 câu: không còn khuôn đề, không thiếu lựa chọn, ví dụ code, schema, tool hay dòng tài liệu. `provenance.rewrite_fix` ghi `v3` hoặc `v3_label` cho các câu đã sửa.

## Kết luận

Hỏng nặng chỉ ở **câu trắc nghiệm bị bỏ lựa chọn** và nhẹ hơn ở **code bị bỏ ví dụ**. Các nguồn còn lại viết lại đúng: giữ nguyên tài liệu, câu hỏi, ràng buộc, schema, tool.

| Vấn đề | Số câu | Mức |
|---|---:|---|
| Trắc nghiệm mất hết lựa chọn | 424 | Hỏng: câu đóng thành câu mở, nhãn mượn sai |
| — trong đó đáp án kiểu "Cả A, B, D đều đúng" | 15 | Hỏng nặng: tài liệu liệt kê sẵn đáp án, không còn gì để làm |
| Trắc nghiệm mất một phần lựa chọn (đa số do đổi chữ trong lựa chọn) | 96 | Cần soát tay |
| Code mất ví dụ / test (humaneval 36, mbpp 25) | 61 | Nhẹ: còn tên hàm, nhưng đặc tả mơ hồ hơn |
| Bỏ "Chỉ trả lời đáp án cuối" (mọi câu exact_match, mcq) | 1.314 | Không hỏng cho train; chỉ ảnh hưởng nếu chấm thật |
| Tool khác bản gốc | 0 | |
| Schema SQL / JSON bị mất | 0 | |

## Trắc nghiệm mất lựa chọn, theo nguồn

| Nguồn | Mất hết | Mất một phần | Tổng mcq |
|---|---:|---:|---:|
| villm_eval_exams | 191 | 37 | 289 |
| villm_eval | 84 | 3 | 105 |
| vmlu | 57 | 8 | 95 |
| vigetext | 45 | 19 | 100 |
| vimmrc | 23 | 8 | 43 |
| alqac | 16 | 20 | 68 |
| gpqa | 5 | 1 | 20 |
| hle | 3 | 0 | 8 |

Ví dụ:

- `doc_0527` (alqac): gốc hỏi mục đích của Quỹ, kèm 4 lựa chọn, đáp án "C. Cả A, B, D đều đúng". Bản viết lại chỉ còn "Quỹ … được sử dụng vào những mục đích gì?" cùng điều luật liệt kê sẵn 3 mục đích. Model chỉ cần chép lại.
- `suyluan_0702` (villm_eval_exams): "Hai tính chất cơ bản của xương là gì nhỉ?" không còn A–D. Từ chọn 1 trong 4 thành tự nhớ.
- `suyluan_0602` (gpqa): "What is the IUPAC name of final product 5…" không còn 4 tên để chọn. Từ chọn thành tự gọi tên, khó hơn hẳn.

Cách viết lại đúng đã có sẵn trong cùng bộ, ví dụ `kienthuc_0830` (lựa chọn đưa vào câu), `kienthuc_0464` và `suyluan_0795` (giữ A–D, chỉ đổi lời).

## Theo từng nguồn

| Nguồn | Kiểu chấm | Đánh giá |
|---|---|---|
| liquid_extract | json_schema | Ổn: giữ tài liệu, schema |
| villm_eval_exams, villm_eval, vmlu, vigetext | mcq | **Hỏng** ở phần mất lựa chọn (xem trên); phần giữ lựa chọn ổn |
| vimmrc, alqac (mcq) | mcq + tài liệu | **Hỏng** ở phần mất lựa chọn: câu đọc hiểu thành tra cứu đáp án nằm sẵn |
| gpqa, hle | mcq | **Hỏng** ở phần mất lựa chọn: đổi hẳn bài toán |
| dolly, ent_rag, techqa, csconda | llm_judge + tài liệu | Ổn |
| benchmax | ifeval / tool / judge | Ổn: giữ đủ ràng buộc định dạng |
| xlam_vi, bfcl, vi_fc_test, when2call, complexfunc | tool_call | Ổn: tool giữ nguyên |
| vifinbench, financebench | exact_match + báo cáo tài chính | Ổn: giữ bảng, câu hỏi, quy tắc làm tròn |
| viquad2, alqac (exact) | exact_match + tài liệu | Ổn: vẫn yêu cầu trích nguyên văn |
| simpleqa, polymath_vi, vi_gsm8k | exact_match | Ổn |
| banking77_vn, banking_sentiment, students_feedback | exact_match (nhãn) | Ổn: giữ danh sách nhãn |
| humaneval, mbpp | code_tests | **Nhẹ**: còn tên hàm, mất ví dụ / test |
| bird_mini_dev | sql_exec | Ổn: giữ schema |
| wildchat_vi, infobench, writingbench, roleplay_bench, viet_robot_small_talk, banking_qa | llm_judge | Ổn |
| phomt, wmt24pp, flores_plus | llm_judge (dịch) | Ổn |

## Hướng khắc phục

1. **Trắc nghiệm, 424 câu mất hết lựa chọn:** viết lại theo quy tắc giữ câu hỏi và đủ 4 lựa chọn, chỉ đổi cách diễn đạt và bỏ khuôn ("Tài liệu:", "Câu hỏi:", "Chỉ trả lời chữ cái…"). Lựa chọn có thể để dạng A–D hoặc đưa vào câu như `kienthuc_0830`. Kiểm tự động: nội dung của mọi lựa chọn trong `eval.choices` phải có trong bản viết lại.
2. **Trắc nghiệm, 96 câu mất một phần:** soát tay. Câu nào chỉ đổi chữ thì giữ; câu thật sự mất lựa chọn thì làm như bước 1.
3. **Code, 61 câu:** viết lại có giữ 1–2 ví dụ vào/ra (doctest của humaneval, assert của mbpp), để đặc tả không mơ hồ hơn bản gốc.
4. **Yêu cầu "chỉ trả lời đáp án":** giữ nguyên cho train, vì đây là dấu vân tay v2 cố ý bỏ. Nếu sau này hỏi thật model trên bản viết lại thì thêm lời yêu cầu ngắn gọn theo cách tự nhiên để bộ chấm đọc được.
5. **Trong lúc chưa viết lại xong:** khi train chỉ dùng bản gốc cho các câu ở bước 1 và 3, bỏ bản viết lại hỏng của chúng.

Danh sách id từng loại lỗi: chạy lại phần kiểm trong báo cáo này. Script kiểm chưa được đưa vào repo.
