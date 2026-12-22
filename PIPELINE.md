# PhyloBench – So sánh Neighbor-Joining (NJ) và Fitch-Margoliash (FM) trong xây dựng cây phát sinh chủng loại

**Học phần:** MAT3390 – Nhập môn Tin sinh học  
**Phạm vi:** Cài đặt từ đầu và so sánh định lượng các phương pháp xây dựng cây phát sinh chủng loại dựa trên ma trận khoảng cách không giả định đồng hồ phân tử: Neighbor-Joining (NJ), Fitch-Margoliash (FM vét cạn) và Hybrid NJ + FM.

## Thành viên nhóm

| STT | Họ và tên | Mã sinh viên |
|---|---|---|
| 1 | Hán Minh Thành | 24001699 |
| 2 | Nguyễn Thế Tráng | 24001710 |
| 3 | Bùi Tiến Thành | 24001698 |

---

## 1. Tổng quan kiến trúc Pipeline

```text
NCBI GenBank (Accession)
   -> [M1] Tải GenBank (.gb), trích xuất FASTA, kiểm tra chất lượng & khóa phiên bản
   -> [M2] Gióng hàng đa trình tự (MUSCLE 5.3), xử lý gap và ký tự mơ hồ N
   -> [M3] Tính ma trận khoảng cách: p-distance, JC69, K2P
   -> [M4] Neighbor-Joining (NJ)        [M5] Fitch-Margoliash (FM vét cạn)
                 \                                  /
                  -> [M6] Hybrid NJ + FM (khởi tạo NJ, tối ưu WLS/NNLS)
   -> [M7] Đọc/xuất Newick, định gốc theo outgroup (Bos_tau), trực quan hóa cây
   -> [M8] Đánh giá: E_FM, %SD, nhánh âm, Robinson-Foulds, Bootstrap
   -> [M9] Đối chiếu ngoài: Biopython (Bio.Phylo) và PHYLIP (neighbor, fitch)
   -> [M10] Đo hiệu năng (thời gian, RAM), kiểm thử pytest, tổng hợp thực nghiệm
```

---

## 2. Bài toán sinh học, Dữ liệu và Input/Output

### Bài toán
Khi tốc độ đột biến không đồng đều giữa các nhánh tiến hóa, hai phương pháp không giả định đồng hồ phân tử là **Neighbor-Joining (NJ)** và **Fitch-Margoliash (FM)** khôi phục cấu trúc cây loài chuẩn và ước lượng độ dài nhánh khác nhau như thế nào?

**Cây chuẩn tham chiếu (6 loài, định gốc theo `Bos_tau`):**
```text
(((((Homo_sap, Pan_tro), Gor_gor), Pon_abe), Mac_mul), Bos_tau)
```

### Bộ dữ liệu (4 gen × 6 loài = 24 trình tự)

| Loài (Label) | Tên khoa học | Vai trò | Bộ gen ty thể (`MT-CYB`, `COI`, `16S`) | Gen nhân `HBB` (mRNA RefSeq) |
|---|---|---|---|---|
| `Homo_sap` | *Homo sapiens* | Ingroup | `NC_012920.1` | `NM_000518.5` |
| `Pan_tro` | *Pan troglodytes* | Ingroup | `NC_001643.1` | `XM_508242.5` |
| `Gor_gor` | *Gorilla gorilla* | Ingroup | `NC_011120.1` | `XM_019036164.3` |
| `Pon_abe` | *Pongo abelii* | Ingroup | `NC_002083.1` | `XM_002822127.6` |
| `Mac_mul` | *Macaca mulatta* | Ingroup | `NC_005943.1` | `NM_001164428.1` |
| `Bos_tau` | *Bos taurus* | Outgroup | `NC_006853.1` | `NM_173917.2` |

**Thống kê 4 gen sau gióng hàng (MUSCLE 5.3):**

| Gen | Bản chất | Độ dài gốc (bp) | Độ dài sau MSA | Cột `complete deletion` | Tỷ lệ gap | Ghi chú sinh học |
|---|---|---|---:|---:|---:|---|
| `MT-CYB` | Ty thể, CDS | 1.140–1.141 | 1.141 | 1.140 (99,91%) | 0,015% | 5 loài linh trưởng có bộ ba kết thúc khuyết `T` |
| `COI` | Ty thể, full CDS | 1.537–1.569 | 1.569 | 1.537 (97,96%) | 1,360% | `Gor_gor` dài 1.537 bp (kết thúc khuyết `T`) |
| `16S` | Ty thể, rRNA | 1.558–1.571 | 1.590 | 1.538 (96,73%) | 1,845% | `Homo_sap` có 1 ký tự `N` chuẩn rCRS (cột 1462) |
| `HBB` | Nhân, CDS | 438–444 | 444 | 438 (98,65%) | 0,225% | Bảo thủ cao (`Homo_sap`–`Pan_tro` khác 1/444 bp) |

### Input / Output
- **Input:** Tập $n$ trình tự FASTA đã gióng hàng độ dài $L$; chế độ xử lý gap (`complete` hoặc `pairwise`); mô hình khoảng cách (`p`, `jc69`, `k2p`).
- **Output:**
  1. Ma trận khoảng cách đối xứng $n \times n$; nhật ký từng bước NJ ($r_i$, ma trận $Q$, độ dài nhánh); bảng xếp hạng toàn bộ $(2n-5)!!$ cây của FM kèm $E_{\text{FM}}$ và `%SD`.
  2. Cây định dạng Newick có độ dài nhánh; hình vẽ cây không gốc và cây định gốc theo `Bos_tau`.
  3. Chỉ số đánh giá: Robinson-Foulds (RF), độ lệch so với `Bio.Phylo`/`PHYLIP`, tỷ lệ Bootstrap, thời gian thực thi (ms) và RAM đỉnh (KB/MB).

---

## 3. Đặc tả kỹ thuật các module

### M1. Thu thập và kiểm định dữ liệu NCBI (`src/fetch_ncbi.py`)
- Đọc danh sách loài, gen và Accession từ `data_M1_tinsinh/config.json`; tải bản ghi GenBank gốc (`.gb`) qua `Bio.Entrez` vào `data_M1_tinsinh/data/raw/`, trích xuất vùng `CDS`/`rRNA` ra `data/fasta/`.
- Lưu siêu dữ liệu tái lập gồm `lock.json`, `manifest.tsv` (tọa độ, độ dài, `%GC`, cảnh báo, `SHA-256`) và `provenance.log`. Hỗ trợ chế độ `--offline` trích xuất lại trực tiếp từ `data/raw/*.gb`.
- Kiểm tra chất lượng: kiểm tra khoảng độ dài kỳ vọng, trùng lặp, phân biệt ký tự chuẩn `ACGT`, ký tự mơ hồ IUPAC (`N`) và báo lỗi với ký tự phi sinh học.

### M2. Gióng hàng đa trình tự và xử lý gap (`src/msa_io.py`, `src/interfaces.py`)
- Gióng hàng 4 file FASTA bằng MUSCLE 5.3 (`tools/muscle.exe`, hỗ trợ tự động nhận `muscle`/`mafft`/`clustalo`), xuất sang `data_M1_tinsinh/data/msa/` kèm báo cáo `msa_summary.tsv`.
- Cài đặt 2 chế độ loại bỏ gap (`-`) và ký tự mơ hồ (`N`/IUPAC):
  - `complete_deletion`: giữ lại các cột mà mọi loài đều thuộc `{A, C, G, T}`.
  - `pairwise_deletion`: giữ lại các cột mà cả hai loài trong cặp đang xét đều thuộc `{A, C, G, T}`.

### M3. Mô hình khoảng cách tiến hóa (`src/distances.py`)
- **p-distance:** $p = n_d / L$.
- **Jukes-Cantor 1969 (JC69):** $D = -\frac{3}{4} \ln\!\left(1 - \frac{4}{3}p\right)$, điều kiện $p < 0{,}75$.
- **Kimura 2-Parameter 1980 (K2P):** $D = -\frac{1}{2} \ln(1 - 2P - Q) - \frac{1}{4} \ln(1 - 2Q)$, với $P$ là tỷ lệ transition, $Q$ là tỷ lệ transversion; điều kiện $1 - 2P - Q > 0$ và $1 - 2Q > 0$.
- Phát hiện và báo lỗi khi $L = 0$ hoặc đối số logarit không dương (bão hòa đột biến).

### M4. Neighbor-Joining (`src/nj.py`)
Với $n$ nút hiện hành, lặp đến khi còn 3 nút:
1. $r_i = \sum_k D(i, k)$.
2. $Q(i, j) = (n - 2) D(i, j) - r_i - r_j$.
3. Chọn cặp $(i, j)$ có $Q(i, j)$ nhỏ nhất (phá hòa theo thứ tự chỉ số nhỏ nhất).
4. $d(i, u) = \frac{D(i, j)}{2} + \frac{r_i - r_j}{2(n - 2)}$, $d(j, u) = D(i, j) - d(i, u)$.
5. $D(u, k) = \frac{D(i, k) + D(j, k) - D(i, j)}{2}$.
6. Khi còn 3 nút cuối $(a, b, c)$, nối vào nút tâm $v$ với $d(a, v) = \frac{D(a,b) + D(a,c) - D(b,c)}{2}$ (tương tự cho $b, c$).

Độ phức tạp thời gian: $O(n^3)$. Ghi nhật ký từng vòng và thống kê số nhánh âm nếu xuất hiện.

### M5. Fitch-Margoliash vét cạn (`src/fm.py`)
1. Sinh toàn bộ $(2n - 5)!!$ cây nhị phân không gốc ($3$ khi $n=4$, $15$ khi $n=5$, $105$ khi $n=6$, $945$ khi $n=7$) bằng phương pháp chèn dần loài thứ $k$ vào từng nhánh của cây $k - 1$ loài.
2. Xây dựng ma trận thiết kế $X \in \{0, 1\}^{\binom{n}{2} \times (2n-3)}$ với $X_{(i,j), e} = 1$ nếu nhánh $e$ nằm trên đường đi giữa $i$ và $j$.
3. Giải bài toán bình phương tối thiểu có trọng số (WLS) với $w_{ij} = 1 / \tilde{D}_{ij}^2$, trong đó $\tilde{D}_{ij} = \max(D_{ij}, 10^{-6})$ nhằm tránh chia cho 0 khi $D_{ij} = 0$ (xảy ra khi Bootstrap trên gen bảo thủ `HBB`):
   $$(X^T W X)\, d = X^T W D.$$
4. Cài đặt biến thể ràng buộc không âm $d \ge 0$ bằng NNLS có trọng số và so sánh với nghiệm không ràng buộc.
5. Hàm mục tiêu và độ lệch chuẩn phần trăm:
   $$E_{\text{FM}} = \sum_{i < j} \frac{(D_{ij} - d_{ij})^2}{\tilde{D}_{ij}^2}, \qquad \%\text{SD} = 100\sqrt{\frac{E_{\text{FM}}}{\binom{n}{2} - (2n - 3)}} \quad (n \ge 4).$$
   Đồng thời tính thêm $\%\text{SD}_{\text{PHYLIP}} = 100\sqrt{\frac{E_{\text{FM}}}{\binom{n}{2} - 1}}$ để đối chiếu trực tiếp với đầu ra của PHYLIP `fitch`.
6. Xếp hạng toàn bộ cây theo $E_{\text{FM}}$ và xuất Top 10.

### M6. Hybrid NJ + FM (`src/hybrid.py`)
- Dùng topology do NJ sinh ra làm cây khởi tạo, sau đó tối ưu lại toàn bộ $2n - 3$ độ dài nhánh theo WLS và NNLS của FM.
- So sánh mức giảm $E_{\text{FM}}$ trước/sau tối ưu và kiểm tra topology có trùng với cây tối ưu vét cạn của FM hay không. Với $n \ge 8$ sử dụng chế độ Hybrid thay cho vét cạn.

### M7. Newick và trực quan hóa (`src/newick.py`)
- Tự cài đặt bộ đọc/xuất chuỗi Newick có độ dài nhánh, định gốc theo outgroup `Bos_tau` và trích xuất danh sách clade/phân hoạch.
- Vẽ cây không gốc và cây có gốc bằng Matplotlib (hoặc `Bio.Phylo` chỉ cho bước vẽ).

### M8. Chỉ số đánh giá (`src/metrics.py`, `src/bootstrap.py`)
- **Robinson-Foulds (RF):** Số phân hoạch (bipartition) không tầm thường khác nhau giữa cây suy luận không gốc và cây chuẩn 6 loài ($\text{RF} \in [0, 6]$ với $n = 6$).
- **Bootstrap:** Lấy mẫu lại có hoàn lại các cột MSA ($100\text{–}500$ lần), chạy lại NJ và FM, tính tỷ lệ hỗ trợ nhánh `(Homo_sap, Pan_tro)` và `((Homo_sap, Pan_tro), Gor_gor)`.

### M9. Đối chiếu công cụ chuẩn (`src/compare_tools.py`)
- Đối chiếu topology và sai lệch độ dài nhánh lớn nhất với `Bio.Phylo` (`DistanceTreeConstructor.nj`) và `PHYLIP` (`neighbor`, `fitch`).

### M10. Hiệu năng và kiểm thử (`src/benchmark.py`, `tests/`)
- Đo thời gian bằng `time.perf_counter()` và RAM đỉnh bằng `tracemalloc` với $n \in \{4, 5, 6, 7, 8, 10\}$ (FM vét cạn đến $n = 7$; $n \ge 8$ dùng Hybrid).
- Bộ kiểm thử `pytest` gồm 4 nhóm:
  1. Ma trận cộng tính hoàn hảo: NJ và FM khôi phục chính xác topology, độ dài nhánh và $E_{\text{FM}} = 0$.
  2. Vi phạm đồng hồ phân tử có nhiễu ở nhánh dài: kiểm tra topology và so sánh $E_{\text{FM}}$.
  3. Ca biên: nhánh âm ở NJ, nghiệm ràng buộc $d \ge 0$ ở FM và trường hợp $D_{ij} = 0$.
  4. Đầu vào lỗi: MSA lệch độ dài, ký tự phi sinh học (`X`, `Z`, chữ số), bão hòa đột biến ở JC69 và K2P.

---

## 4. Ví dụ kiểm chứng số học (4 loài)

Xét ma trận khoảng cách $D$ trên 4 loài từ cây thật `((A,B),(C,D))` với tốc độ tiến hóa không đều ($A, C$ chậm; $B, D$ nhanh) và có nhiễu $+2$ tại $D(B,D)$:

| | A | B | C | D |
|---|---:|---:|---:|---:|
| **A** | 0 | 6 | 4 | 9 |
| **B** | 6 | 0 | 8 | 15 |
| **C** | 4 | 8 | 0 | 7 |
| **D** | 9 | 15 | 7 | 0 |

- **Neighbor-Joining:**
  - $r_A = 19,\; r_B = 29,\; r_C = 19,\; r_D = 31$; cặp nhỏ nhất $Q(A,B) = Q(C,D) = -36$.
  - Chọn `(A,B)`: $d(A,u) = 0{,}5$, $d(B,u) = 5{,}5$; khoảng cách rút gọn $D(u,C) = 3$, $D(u,D) = 9$, $D(C,D) = 7$.
  - Ba nhánh cuối: $d(u,v) = 2{,}5$, $d(C,v) = 0{,}5$, $d(D,v) = 6{,}5$.
  - Kết quả: topology đúng `((A,B),(C,D))`, $\hat{d}_{AC} = 3{,}5$, $\hat{d}_{BD} = 14{,}5$, $E_{\text{FM}}(\text{NJ}) = 0{,}023729$.
- **Fitch-Margoliash (WLS, $w_{ij} = 1/D_{ij}^2$):**
  - Xét 3 cây ứng viên: `((A,B),(C,D))`, `((A,C),(B,D))`, `((A,D),(B,C))`.
  - Cây tối ưu là `((A,B),(C,D))` với 5 độ dài nhánh `(A, B, C, D, nhánh trong)` = `[0,7927; 5,2073; 0,7487; 6,2513; 2,3756]`.
  - Khoảng cách ước lượng: $\hat{d}_{AC} = 3{,}9171$ (sát dữ liệu $4$), $E_{\text{FM}}(\text{FM}) = 0{,}010363$ (giảm 56,3% so với NJ).

---

## 5. Thiết kế thực nghiệm và giới hạn sinh học

### Thực nghiệm chính
1. Tổ hợp thực nghiệm: 4 gen × 3 mô hình khoảng cách (`p`, `JC69`, `K2P`) × 2 chế độ gap (`complete`, `pairwise`) × 3 phương pháp (NJ, FM, Hybrid).
2. Bảng tổng hợp: topology, RF với cây chuẩn, $E_{\text{FM}}$, `%SD`, số nhánh âm và Top 10 cây FM cho từng gen ($n = 6$, 105 cây).
3. Đánh giá độ ổn định Bootstrap nhánh `(Homo_sap, Pan_tro)` và `((Homo_sap, Pan_tro), Gor_gor)`; so sánh nhóm gen ty thể với gen nhân `HBB`.
4. Biểu đồ hiệu năng (thời gian, RAM) theo $n$ và bảng đối chiếu với `Bio.Phylo` và `PHYLIP`.

### Giới hạn diễn giải
- Cây dựng từ một gen đơn lẻ là cây gen, không đồng nhất tuyệt đối với cây loài (*Incomplete Lineage Sorting*; gen ty thể chỉ phản ánh dòng mẹ; gen nhân quá bảo thủ như `HBB` có ít vị trí mang thông tin phân loại).
- Độ dài nhánh biểu diễn số thay thế kỳ vọng trên mỗi vị trí nucleotide, không trực tiếp cho biết thời điểm phân tách theo triệu năm khi chưa hiệu chuẩn hóa thạch.
- $E_{\text{FM}}$ và `%SD` nhỏ chỉ đo mức độ khớp với ma trận khoảng cách, không khắc phục được sai lệch do MSA kém hoặc bão hòa đột biến.

---

## 6. Cấu trúc thư mục và hướng dẫn chạy

```text
MAT3390-PhyloBench/
├── README.md
├── PIPELINE.md
├── requirements.txt
├── app.py                                     # Ứng dụng Web tương tác (Streamlit)
├── .streamlit/
│   └── config.toml                            # Cấu hình giao diện & server Streamlit
├── tools/
│   └── muscle.exe                             # MUSCLE 5.3 (Windows)
├── data_M1_tinsinh/
│   ├── config.json                            # Cấu hình 4 gen, 6 loài
│   └── data/
│       ├── raw/                               # 12 file GenBank gốc (.gb)
│       ├── fasta/                             # 4 file FASTA chưa gióng hàng (M1)
│       ├── msa/                               # 4 file FASTA đã gióng hàng + msa_summary (M2)
│       ├── distances/                         # 24 ma trận khoảng cách (.tsv, .phy) + m3_summary (M3)
│       ├── lock.json                          # Khóa phiên bản Accession
│       ├── manifest.tsv                       # Bảng kiểm kê 24 trình tự + SHA-256
│       └── provenance.log
├── src/
│   ├── __init__.py
│   ├── interfaces.py                          # Kiểu dữ liệu chung: MSA, DistanceMatrix, TreeResult
│   ├── fetch_ncbi.py                          # M1: Tải/trích xuất dữ liệu NCBI
│   ├── msa_io.py                              # M2: Gióng hàng MSA & xử lý gap/N
│   ├── distances.py                           # M3: p-distance, JC69, K2P
│   ├── nj.py                                  # M4: Neighbor-Joining
│   ├── fm.py                                  # M5: Fitch-Margoliash (WLS, NNLS)
│   ├── hybrid.py                              # M6: Hybrid NJ + FM
│   ├── newick.py                              # M7: Newick, định gốc & vẽ cây
│   ├── metrics.py                             # M8: Robinson-Foulds, E_FM, %SD
│   ├── bootstrap.py                           # M8: Bootstrap
│   ├── compare_tools.py                       # M9: Đối chiếu Bio.Phylo & PHYLIP
│   └── benchmark.py                           # M10: Đo thời gian, RAM & tổng hợp thực nghiệm
├── notebooks/
│   ├── M1_thu_thap_du_lieu_Colab.ipynb        # M1: Thu thập & kiểm kê dữ liệu NCBI
│   ├── M2_msa_va_xu_ly_gap.ipynb              # M2: Gióng hàng MSA & xử lý gap/N
│   ├── M3_khoang_cach.ipynb                   # M3: Ma trận khoảng cách p, JC69, K2P
│   ├── M4_neighbor_joining.ipynb              # M4: Neighbor-Joining & 24 cây NJ
│   ├── M5_fitch_margoliash.ipynb              # M5: Fitch-Margoliash vét cạn (WLS/NNLS)
│   ├── M6_hybrid_nj_fm.ipynb                  # M6: Hybrid NJ + FM
│   ├── M7_newick_va_ve_cay.ipynb              # M7: Đọc/xuất Newick & trực quan hóa cây
│   ├── M8_danh_gia_va_bootstrap.ipynb         # M8: Robinson-Foulds, %SD & Bootstrap
│   ├── M9_doi_chieu_cong_cu.ipynb             # M9: Đối chiếu Bio.Phylo & PHYLIP
│   └── M10_benchmark_va_tong_hop.ipynb        # M10: Benchmark thời gian/RAM & tổng hợp cuối
└── tests/
    ├── conftest.py
    ├── test_distances.py                      # Kiểm thử M3
    ├── test_nj.py                             # Kiểm thử M4
    ├── test_fm.py                             # Kiểm thử M5
    ├── test_hybrid.py                         # Kiểm thử M6
    ├── test_newick.py                         # Kiểm thử M7
    ├── test_m8.py                             # Kiểm thử M8
    ├── test_m9.py                             # Kiểm thử M9
    └── test_benchmark.py                      # Kiểm thử M10 & đầu-cuối (4 nhóm)
```

### Cài đặt và chạy nhanh

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chạy toàn bộ bộ kiểm thử tự động (188/188 passed)
pytest -v

# 3. Chạy lại M1 (chế độ offline từ 12 file .gb có sẵn, hoặc online với --email)
python -m src.fetch_ncbi --offline

# 4. Chạy M2 (gióng hàng 4 gen bằng MUSCLE 5.3 và xuất bảng thống kê gap/N)
python -m src.msa_io

# 5. Chạy ứng dụng Web tương tác (Streamlit) cục bộ
#    Hoặc truy cập bản online 24/7: https://mat3390-phylobench.streamlit.app
streamlit run app.py
```

Thành viên có thể mở trực tiếp các notebook trong thư mục `notebooks/` trên VS Code và bấm **Run All** để chạy từng module.

---

## 7. Tài liệu tham khảo

- Saitou, N., & Nei, M. (1987). The neighbor-joining method: a new method for reconstructing phylogenetic trees. *Molecular Biology and Evolution*, 4(4), 406–425.
- Fitch, W. M., & Margoliash, E. (1967). Construction of phylogenetic trees. *Science*, 155(3760), 279–284.
- Kuhner, M. K., & Felsenstein, J. (1994). A simulation comparison of phylogeny algorithms under equal and unequal evolutionary rates. *Molecular Biology and Evolution*, 11(3), 459–468.
- Felsenstein, J. (2004). *Inferring Phylogenies*. Sinauer Associates.
- Jukes, T. H., & Cantor, C. R. (1969). Evolution of protein molecules. In *Mammalian Protein Metabolism* (pp. 21–132). Academic Press.
- Kimura, M. (1980). A simple method for estimating evolutionary rates of base substitutions through comparative studies of nucleotide sequences. *Journal of Molecular Evolution*, 16(2), 111–120.
