# MAT3390-PhyloBench

**So sánh thuật toán Neighbor-Joining (NJ), Fitch-Margoliash (FM) và Hybrid NJ + FM trên dữ liệu trình tự DNA thực tế**

- **Học phần:** MAT3390 – Nhập môn Tin sinh học (Trường Đại học Khoa học Tự nhiên – ĐHQGHN)
- **Giảng viên hướng dẫn:** PGS.TS. Nguyễn Thị Hồng Minh
- **Kho mã nguồn GitHub:** https://github.com/MinhThanh-Han/MAT3390-PhyloBench
- **Ứng dụng Web tương tác (Online 24/7):** https://mat3390-phylobench.streamlit.app
- **Đặc tả kỹ thuật đầy đủ:** Xem [PIPELINE.md](PIPELINE.md)

---

## Thành viên nhóm (Gr04) & Đánh giá mức độ đóng góp

| STT | Họ và tên | Mã sinh viên | Phân công chính | Tỉ lệ đóng góp |
|---|---|---|---|---:|
| 1 | Hán Minh Thành | `24001699` | Quản lý pipeline, M2, M6, M8, M9, M10, Web App (`app.py`), viết báo cáo | 35% |
| 2 | Nguyễn Thế Tráng | `24001710` | M1 (Thu thập dữ liệu NCBI), M3 (Khoảng cách tiến hóa), M4 (Neighbor-Joining), làm slide | 35% |
| 3 | Bùi Tiến Thành | `24001698` | M5 (Fitch-Margoliash WLS/NNLS), M7 (Newick & vẽ cây), làm slide | 30% |
| | **Tổng cộng** | | | **100%** |

---

## Bộ dữ liệu thực nghiệm (4 gen × 6 loài = 24 trình tự NCBI GenBank)

- **6 loài:** `Homo_sap` (*Homo sapiens*), `Pan_tro` (*Pan troglodytes*), `Gor_gor` (*Gorilla gorilla*), `Pon_abe` (*Pongo abelii*), `Mac_mul` (*Macaca mulatta*) và loài ngoại nhóm (outgroup) `Bos_tau` (*Bos taurus*).
- **4 gen:** 3 gen ty thể (`MT-CYB`, `COI`, `16S`) và 1 gen nhân (`HBB`).
- **Cây chuẩn tham chiếu (định gốc theo `Bos_tau`):**
  ```text
  (((((Homo_sap, Pan_tro), Gor_gor), Pon_abe), Mac_mul), Bos_tau);
  ```
- Toàn bộ 12 tệp GenBank gốc (`.gb`) được lưu trong `data_M1_tinsinh/data/raw/`, khóa phiên bản bằng `lock.json` và kiểm chứng toàn vẹn qua mã băm SHA-256 trong `manifest.tsv` (hỗ trợ tái lập ngoại tuyến 100%).

---

## Kiến trúc 10 Module (M1 → M10) & Web App

| Module | Chức năng chính | Mã nguồn (`src/`) | Kiểm thử (`tests/`) | Notebook (`notebooks/`) |
|---|---|---|---|---|
| **M1** | Tải GenBank, trích xuất FASTA, khóa phiên bản & SHA-256 | `src/fetch_ncbi.py` | — | `notebooks/M1_thu_thap_du_lieu_Colab.ipynb` |
| **M2** | Gióng hàng đa trình tự (MUSCLE 5.3), xử lý gap & ký tự `N` | `src/interfaces.py`, `src/msa_io.py` | — | `notebooks/M2_msa_va_xu_ly_gap.ipynb` |
| **M3** | Mô hình khoảng cách `p-distance`, `JC69`, `K2P` (24 ma trận) | `src/distances.py` | `tests/test_distances.py` | `notebooks/M3_khoang_cach.ipynb` |
| **M4** | Neighbor-Joining cài đặt từ đầu, độ phức tạp $O(n^3)$ | `src/nj.py` | `tests/test_nj.py` | `notebooks/M4_neighbor_joining.ipynb` |
| **M5** | Fitch-Margoliash vét cạn $(2n-5)!!$ cây (WLS & NNLS $d \ge 0$) | `src/fm.py` | `tests/test_fm.py` | `notebooks/M5_fitch_margoliash.ipynb` |
| **M6** | Hybrid NJ + FM (topology NJ + tối ưu độ dài nhánh WLS/NNLS) | `src/hybrid.py` | `tests/test_hybrid.py` | `notebooks/M6_hybrid_nj_fm.ipynb` |
| **M7** | Đọc/xuất Newick, định gốc theo outgroup `Bos_tau` & vẽ cây | `src/newick.py` | `tests/test_newick.py` | `notebooks/M7_newick_va_ve_cay.ipynb` |
| **M8** | Đánh giá Robinson-Foulds (RF), $E_{\text{FM}}$, `%SD` & Bootstrap | `src/metrics.py`, `src/bootstrap.py` | `tests/test_m8.py` | `notebooks/M8_danh_gia_va_bootstrap.ipynb` |
| **M9** | Đối chiếu công cụ chuẩn `Bio.Phylo` và hỗ trợ `PHYLIP` | `src/compare_tools.py` | `tests/test_m9.py` | `notebooks/M9_doi_chieu_cong_cu.ipynb` |
| **M10** | Đo hiệu năng (thời gian, RAM đỉnh), kiểm thử đầu-cuối & tổng hợp | `src/benchmark.py` | `tests/test_benchmark.py` | `notebooks/M10_benchmark_va_tong_hop.ipynb` |
| **Web** | Giao diện tương tác khám phá 24 tổ hợp & chạy thử dữ liệu mới | `app.py`, `.streamlit/config.toml` | Streamlit `AppTest` | Online: https://mat3390-phylobench.streamlit.app |

---

## Hướng dẫn cài đặt và sử dụng

### 1. Yêu cầu môi trường & cài đặt thư viện
- Yêu cầu **Python 3.10+** (khuyến nghị 3.11+).
- Cài đặt các thư viện phụ thuộc:
  ```bash
  pip install -r requirements.txt
  ```

### 2. Chạy bộ kiểm thử tự động (`pytest` – 188/188 passed)
```bash
pytest -v
```

### 3. Chạy ứng dụng Web tương tác (Streamlit)
- **Truy cập trực tiếp không cần cài đặt:** https://mat3390-phylobench.streamlit.app
- **Hoặc chạy cục bộ trên máy cá nhân:**
  ```bash
  streamlit run app.py
  ```
  Ứng dụng gồm 4 tab: *(1) Dữ liệu & Ma trận khoảng cách*, *(2) So sánh cây NJ – FM – Hybrid + Top 10 FM + Nhật ký ma trận $Q$*, *(3) Tổng hợp 24 tổ hợp, Bootstrap, Bio.Phylo & Benchmark*, *(4) Phòng thí nghiệm sống cho phép chỉnh sửa ma trận $n \times n$ hoặc tải lên tệp MSA `.fasta` bất kỳ*.

### 4. Chạy lại quy trình dữ liệu từ dòng lệnh (tùy chọn)
```bash
# Tái trích xuất 24 trình tự FASTA từ 12 tệp GenBank gốc (chế độ ngoại tuyến)
python -m src.fetch_ncbi --offline

# Chạy gióng hàng đa trình tự bằng MUSCLE 5.3 (tools/muscle.exe) và xuất msa_summary
python -m src.msa_io
```

### 5. Xem kết quả và chạy lại từng Jupyter Notebook
Mở trực tiếp các tệp trong thư mục `notebooks/` trên VS Code hoặc Jupyter Notebook (đều đã nhúng sẵn toàn bộ bảng kết quả và biểu đồ). Để xem bảng tổng hợp cuối cùng của toàn bộ thực nghiệm, mở **[notebooks/M10_benchmark_va_tong_hop.ipynb](notebooks/M10_benchmark_va_tong_hop.ipynb)**.
