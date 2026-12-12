# MAT3390-PhyloBench

So sánh định lượng **Neighbor-Joining (NJ)**, **Fitch-Margoliash (FM vét cạn)** và **Hybrid NJ + FM** trong xây dựng cây phát sinh chủng loại từ trình tự DNA thực tế (không giả định đồng hồ phân tử).

**Học phần:** MAT3390 – Nhập môn Tin sinh học  
**Đặc tả đầy đủ:** Xem [PIPELINE.md](PIPELINE.md)

---

## Thành viên nhóm

| STT | Họ và tên | Mã sinh viên |
|---|---|---|
| 1 | Hán Minh Thành | 24001699 |
| 2 | Nguyễn Thế Tráng | 24001710 |
| 3 | Bùi Tiến Thành | 24001698 |

---

## Bộ dữ liệu thực nghiệm (4 gen × 6 loài = 24 trình tự từ NCBI GenBank)

- **6 loài:** `Homo_sap` (*Homo sapiens*), `Pan_tro` (*Pan troglodytes*), `Gor_gor` (*Gorilla gorilla*), `Pon_abe` (*Pongo abelii*), `Mac_mul` (*Macaca mulatta*) và loài nhóm ngoài (outgroup) `Bos_tau` (*Bos taurus*).
- **4 gen:** 3 gen ty thể (`MT-CYB`, `COI`, `16S`) và 1 gen nhân (`HBB`).
- **Cây chuẩn tham chiếu (6 loài, định gốc theo `Bos_tau`):**
  ```text
  (((((Homo_sap, Pan_tro), Gor_gor), Pon_abe), Mac_mul), Bos_tau)
  ```

---

## Kiến trúc 10 Module (M1 → M10)

| Module | Chức năng chính | Mã nguồn (`src/`) | Kiểm thử (`tests/`) | Notebook (`notebooks/`) |
|---|---|---|---|---|
| **M1** | Tải GenBank, trích xuất FASTA, khóa phiên bản & checksum SHA-256 | `src/fetch_ncbi.py` | — | `notebooks/M1_thu_thap_du_lieu_Colab.ipynb` |
| **M2** | Gióng hàng đa trình tự (MUSCLE 5.3), xử lý gap & ký tự mơ hồ `N` | `src/interfaces.py`, `src/msa_io.py` | — | `notebooks/M2_msa_va_xu_ly_gap.ipynb` |
| **M3** | Mô hình khoảng cách `p-distance`, `JC69`, `K2P` (24 ma trận) | `src/distances.py` | `tests/test_distances.py` | `notebooks/M3_khoang_cach.ipynb` |
| **M4** | Neighbor-Joining cài đặt từ đầu, độ phức tạp $O(n^3)$ | `src/nj.py` | `tests/test_nj.py` | `notebooks/M4_neighbor_joining.ipynb` |
| **M5** | Fitch-Margoliash vét cạn $(2n-5)!!$ cây (WLS & NNLS $d \ge 0$) | `src/fm.py` | `tests/test_fm.py` | `notebooks/M5_fitch_margoliash.ipynb` |
| **M6** | Hybrid NJ + FM (lấy topology NJ, tối ưu độ dài nhánh WLS/NNLS) | `src/hybrid.py` | `tests/test_hybrid.py` | `notebooks/M6_hybrid_nj_fm.ipynb` |
| **M7** | Đọc/xuất Newick, định gốc theo outgroup `Bos_tau` & vẽ cây | `src/newick.py` | `tests/test_newick.py` | `notebooks/M7_newick_va_ve_cay.ipynb` |
| **M8** | Đánh giá Robinson-Foulds (RF), $E_{\text{FM}}$, `%SD` & Bootstrap | `src/metrics.py`, `src/bootstrap.py` | `tests/test_m8.py` | `notebooks/M8_danh_gia_va_bootstrap.ipynb` |
| **M9** | Đối chiếu công cụ chuẩn `Bio.Phylo` và `PHYLIP` (`neighbor`, `fitch`) | `src/compare_tools.py` | `tests/test_m9.py` | `notebooks/M9_doi_chieu_cong_cu.ipynb` |
| **M10** | Đo hiệu năng (thời gian, RAM đỉnh), kiểm thử đầu-cuối & tổng hợp | `src/benchmark.py` | `tests/test_benchmark.py` | `notebooks/M10_benchmark_va_tong_hop.ipynb` |

---

## Cài đặt và chạy nhanh

```bash
# 1. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt

# 2. Chạy toàn bộ bộ kiểm thử tự động (188 bài test bao phủ M2 -> M10)
pytest -v

# 3. Chạy lại M1 (chế độ offline từ 12 file .gb có sẵn) & M2 (MUSCLE 5.3)
python -m src.fetch_ncbi --offline
python -m src.msa_io
```

Để xem toàn bộ bảng số liệu, biểu đồ hiệu năng, Top 10 cây FM, Bootstrap và kết luận tổng hợp cho báo cáo, mở trực tiếp **[notebooks/M10_benchmark_va_tong_hop.ipynb](notebooks/M10_benchmark_va_tong_hop.ipynb)** trên VS Code.
