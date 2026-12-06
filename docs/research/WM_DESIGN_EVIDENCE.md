# WM có tự "design" được recovery data không? Kiểm toán bằng chứng (2026-12-07)

Câu hỏi (user, 2026-12-07): WM chỉ dùng để xếp thứ tự ứng viên thì phí; nó nên tự construct cách recover. Trước khi
đề xuất thuật toán (PLAN "ARG"), file này gom **mọi bằng chứng đã đo** về chuyện để WM tự thiết kế / tự chấm recovery,
trên **nhiều loại model**, kèm nguồn. Không có số mới; mọi số đều trích từ RESULTS / `runs/_analysis`.

Định nghĩa dùng xuyên suốt:
- **gap** = C^π trên end state *tưởng tượng* − C^π trên end state *thật* của cùng bridge (cùng action, replay trong sim).
- **FP** = P(fail trong sim | dự đoán > 0.5). **N** = số ứng viên mà search tối ưu trên đó (áp lực chọn).
- "WM design" = WM (± critic) quyết định action / dữ liệu; "WM rank" = WM chỉ xếp hạng, sim verify quyết định nhãn.

## 1. Kết luận một dòng

Trên 10+ cấu hình WM / critic khác nhau (DINOv2 latent, V-JEPA 2-AC 1B, ensemble 2 WM, 6 biến thể WM-DAgger / 3D-aux × 3
seed, động lực học object privileged, critic 3D / CoT / implicit, hai suite + hai policy), **WM đều calibrate tốt trên ứng
viên nó không chọn, nhưng bị khai thác ngay khi nó được tối ưu**: gap tăng đơn điệu theo N, FP của pick 0.65-0.85, và
mọi cách dùng output của WM làm dữ liệu (không verify) đều **thua cả không train**. Không model nào thoát được quy luật
này. Thứ ổn định duy nhất là nhãn trên **state thật** (critic trên true end latent AUC 0.85-0.91).

## 2. Bảng bằng chứng theo loại model

### 2a. WM bị khai thác khi được tối ưu (search-level, cùng ứng viên được replay trong sim)

| # | Model (loại) | Ứng viên không chọn (random) | Pick do search chọn | Áp lực N tăng | Nguồn |
|---|---|---|---|---|---|
| 1 | WM v1: DINOv2 patch, 2 cam, latent dynamics + C^π v2 (Spatial, SmolVLA) | gap −0.003, AUC 0.83 (≈ true 0.85) | wm_diverse: C mơ 0.727 vs thật 0.265, SR 0.171, FP 0.79 | gap WM −0.01 / +0.09 / +0.22 / +0.33 tại N = 8 / 32 / 128 / 512; AUC(mơ) 0.88 → 0.65 | RESULTS "RQ3 follow-up" step 1 |
| 2 | WM v2 + critic v3 train trên broad-action (collect_wide) | – | wm_plan_v2 solved 0.398 vs library 0.458 (p 0.21), hits −0.64 / inst (p 0.02) | – | RESULTS "M11" arm B |
| 3 | V-JEPA 2-AC (ViT-g 1B frozen + AC predictor 305M, DROID, fine-tune LIBERO) | gap ≈ 0, AUC 0.863 | FP 0.828 (wm_unc_l0), ECE 0.72 | top-4 C^π 0.12 / 0.36 / 0.61 / 0.79 vs real p@4 0.06 / 0.12 / 0.12 / 0.14 | RESULTS "RQ3 follow-up" step 2 |
| 4 | Ensemble 2 WM khác họ (WM v1 × V-JEPA), J = min | – | FP 0.70 (tốt nhất), nhưng **khi cả hai cùng báo thành công vẫn fail 58-74 %** | – | RESULTS "Cross-WM disagreement" |
| 5 | E1: 6 WM retrain (A0 retrain, A1 WM-DAgger, A2 DAgger + 3D/contact aux, A2x3 DAgger 3×, A3 aux only, A4) × 3 seed | gap −0.006..−0.014 (|gap| < 0.05 ở 90 %) | trên pick của WM v1 (không phải của chính nó): gap +0.074..+0.098 (WM v1 +0.370) | **search của chính mỗi WM**: gap +0.405..+0.487 tại bud512, +0.524..+0.562 tại unc; không arm nào giảm gap ≥ 0.05 so với control có CI | `runs/_analysis/e1/e1.md` §1-3 (chưa đăng ký vào RESULTS) |
| 6 | E2: ObjDyn, động lực học rigid object-centric trên **state privileged** | – | P(fail \| WM v1 > 0.5 & ObjDyn đồng ý) = 0.608 (rule ≤ 0.50 FAIL); tương quan lỗi với WM v1 chỉ +0.15 | – | `runs/_analysis/e2/e2.md` (a)-(d) |
| 7 | Geometry head trên WM latent (RGR) | AUC GeomInvalid 0.86 trên latent thật | 0.61 trên end state tưởng tượng; forward correction: C mơ 0.41 vs thật 0.15-0.16 | – | RESULTS "RGR" |
| 8 | CRIT-V: critic 3D oracle (pc_true), 3D dự đoán, chain-of-dynamics, implicit (Goal + Spatial, 3 seed) | – | không biến thể nào giảm FP@top4 có ý nghĩa (Goal: 0.68-0.71; Spatial best −0.028) | – | RESULTS "CRIT-V" |
| 9 | **Goal WM** (LIBERO-Goal, policy π0 3B + LoRA, WM + C^π riêng) | – | C^π shipped: pred − SR trên pick +0.373, FP@top4 0.783 | – | RESULTS "CRIT-V" (Goal table) |

Đọc: hai policy (SmolVLA, π0), hai suite (Spatial, Goal), WM từ 2 cam DINOv2 tự train tới foundation 1B, ensemble khác
họ, DAgger trên đúng các pick bị khai thác, thêm 3D / contact, và cả mô hình object privileged: **cùng một mẫu hình**.
DAgger (E1) sửa được lỗi trên các pick *cũ* (gap 0.37 → 0.08) nhưng search *mới* lập tức tìm lỗ hổng mới (gap 0.43).
Đây là winner's curse / Goodhart, không phải do một WM cụ thể yếu.

Phân rã (RQ3): 80-85 % over-optimism nằm ở **image token tưởng tượng của end state**; critic trên state thật chỉ lạc
quan +0.05..+0.11 (cũng bị khai thác nhưng nhẹ hơn 3-6 lần). Sai số latent trung bình của WM *không* lớn hơn trên pick
(MSE 0.32 vs 0.34): search chọn những bridge mà lỗi (cỡ bình thường) **chỉ đúng về hướng C^π thưởng**.

### 2b. Khi output của WM thành dữ liệu train (policy-level, 560 ep test + nominal)

| # | WM "design" cái gì | Kết quả | So với | Nguồn |
|---|---|---|---|---|
| 10 | Nhãn advantage tưởng tượng (RISE-style), không verify | RSR 0.068-0.113, nominal −2..−8 pt; precision nhãn dương **0.185** (mơ V 0.81) | dưới cả π0 (0.118) và π1-nominal (0.138) | RESULTS "B3.2" |
| 11 | Future end state tưởng tượng làm target (action-free), lọc bằng C^π | 0.125 ± 0.002 (3 seed); sim success của future được lọc 0.16 trong khi C^π mơ 0.86 | = không lọc 0.120 = demo-only 0.136; π1 0.418 | RESULTS "6-arm" arm 3/4, "RQ2" |
| 12 | Trộn future tưởng tượng vào dữ liệu thật | 0.370 | **−0.049** [−0.088, −0.008] vs π1 | RESULTS "6-arm" arm 5 |
| 13 | Mục tiêu "giống goal" trong latent (DINO-WM style) | 0.187 ± 0.002 | −0.230 vs competence-selected | report §4.1, RESULTS "Baseline summary" |
| 14 | WM tự plan từ noise (CEM trong mơ, không library) | solved 0.373-0.398 vs library 0.458-0.467; success jerk 0.22-0.23 vs 0.10, manifold dist 0.95 vs 0.61; 83 % strategy cells mới nhưng chỉ +2 instance ngoài library | library + WM rank | RESULTS "M11" |
| 15 | WM rank + sim verify (thiết kế hiện tại) | π1 **0.418 ± 0.021**, nominal 0.785; hits/sim 0.171 vs random 0.062 | +0.28 vs demo-only | RESULTS "6-arm", "M5b" |

Đọc: số 15 là thứ duy nhất dương, và nó dương **vì** nhãn đến từ sim. Số 14 cho thấy phía "tích cực" của ý tưởng: WM có
tìm ra chiến lược mới (83 % cells chưa thấy), nhưng các chiến lược đó giật và lệch manifold, và cộng thêm rất ít.

### 2c. Bằng chứng ngoài (đã kiểm tra ID trên arXiv API 2026-12-07)

| Bài | Model | Bằng chứng |
|---|---|---|
| CureWM [2610.09134](https://arxiv.org/abs/2610.09134) | Cosmos Policy, Ctrl-World (video WM) | 4 checkpoint "dream of success": dự đoán giống thành công trên failure counterfactual đã kiểm chứng |
| 2610.41970 (trong RELATED_WORK L9) | Cosmos Policy | value selector kém random |
| METRO-WM [2609.31868](https://arxiv.org/abs/2609.31868) | JEPA hierarchical planners | subgoal latent sinh tự do thường không đạt được về vật lý; sửa bằng subgoal = state thật lấy từ graph |
| Graph Anchors [2611.34509](https://arxiv.org/abs/2611.34509) | 6 representation incl. pixels, V-JEPA 2; LeWM | khoảng cách latent tới goal mất tín hiệu khi xa và **nặng về tay hơn vật** → hỏng lúc tiếp xúc; sửa bằng anchor trên frame thật |
| GRAIL [2606.05160](https://arxiv.org/abs/2606.05160) | video foundation model (Kling) → 4D → G1 | chỉ 81.4 % motion tái dựng được tracker vật lý làm lại; bước failure-filter "discards a non-trivial fraction"; dữ liệu phát hành là thứ **sim thực hiện được**, không phải video |
| 2512.09929 (ICLR 2026), RP1 2608.18669 | DINO-WM, LeWM / PLDM | DAgger cho WM: kết quả trái chiều (không giúp gradient planning / giúp sau 1 vòng Dyna) |

## 3. Những gì WM làm tốt (và nên được giao)

- Dự đoán **ngắn hạn, không bị chọn**: random gap ≈ 0, AUC 0.83-0.86 (WM v1, V-JEPA); |gap| < 0.05 trên 90 % ứng viên
  random ở mọi WM của E1.
- Lỗi ở áp lực thấp nhỏ: gap ≈ 0 tại N = 8, +0.09 tại N = 32.
- Đọc quan hệ tay-vật / tiếp xúc từ latent **thật** tốt (contact AUC 0.955, gripper-obj MAE 2.5 cm).
- Đề xuất được chiến lược mới (M11: 83 % cells mới) khi được phép plan.
- Critic trên state **thật** tin được (AUC 0.85-0.91 ở mọi budget).

## 4. Các yêu cầu cho một thuật toán "WM design" ổn định (rút ra từ bảng trên)

| Yêu cầu | Vì bằng chứng |
|---|---|
| R1. Không bao giờ tối ưu C^π (hay value bất kỳ) trên end state **tưởng tượng** | #1, #3, #5, #9: đó chính là đại lượng bị khai thác |
| R2. Giới hạn áp lực tối ưu lên phần tưởng tượng (N nhỏ, tập ứng viên hữu hạn) | gap tăng đơn điệu theo N (#1, #3) |
| R3. WM chỉ trả lời câu hỏi **cục bộ, ngắn hạn**, có ground truth trên state thật | random calibrated (§3); lỗi tăng theo horizon |
| R4. Mọi mẩu dữ liệu phải có action thực thi được, và được sim verify | #10-#12 |
| R5. Đích phải là **state thật** mà π làm tiếp được, không phải latent "giống goal" | #13, METRO-WM, Graph Anchors |
| R6. Đo khoảng cách theo vật, không theo tay | Graph Anchors (b); #7 |
| R7. Có tín hiệu thứ hai ít tương quan lỗi (object-centric) làm veto | #4 (tương quan cao) vs #6 (tương quan +0.15, FP@top4 0.76 → 0.53) |
| R8. Ưu tiên chuyển động về phía manifold của π (smooth, ít đổi gripper) | #14 (jerk 2×, manifold 0.95) |

Thuật toán đề xuất thoả R1-R8: **ARG (Anchored Recovery Graph)**, xem `experiments/PLAN.md` mục "ARG".
