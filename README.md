# Optimalisasi Performa Sentio

## Deskripsi Proyek

Sentio adalah sistem klasifikasi emosi berbasis suara menggunakan teknologi IoT, yang memanfaatkan mikrokontroler ESP32 dan mikrofon I2S. Repositori ini mendokumentasikan proses optimalisasi performa dengan membandingkan kondisi aplikasi sebelum dan sesudah optimalisasi.

## Tujuan

- Mengukur performa awal aplikasi.
- Mengidentifikasi hambatan (bottleneck) performa.
- Menerapkan peningkatan performa.
- Membandingkan hasil sebelum dan sesudah optimalisasi.
- Mendokumentasikan hasil pengujian performa.

## Struktur Branch

| Branch | Deskripsi |
|---|---|
| main | Dokumentasi utama |
| baseline | Aplikasi sebelum optimalisasi |
| optimized | Aplikasi setelah optimalisasi |

## Alat Pengujian

- Google Lighthouse: Evaluasi performa situs web.
- k6: Pengujian beban (load testing) pada backend.
- GitHub: Kontrol versi dan dokumentasi.

## Optimalisasi Performa

Optimalisasi mencakup:
- Optimalisasi HTML, CSS, dan JavaScript.
- Kompresi gambar.
- Optimalisasi respons API.
- Peningkatan pemrosesan backend.
- Peningkatan transmisi data IoT.

## Hasil Pengujian

### Lighthouse
- Baseline: Lihat `baseline/lighthouse/`
- Optimized: Lihat `optimized/lighthouse/`

### k6
- Baseline: Lihat `baseline/k6/`
- Optimized: Lihat `optimized/k6/`

## Tangkapan Layar

Tangkapan layar kondisi sebelum dan sesudah optimalisasi tersedia di masing-masing folder terkait.

## Kesimpulan

Repositori ini menyediakan dokumentasi serta perbandingan terukur mengenai performa Sentio sebelum dan sesudah optimalisasi. Hasil pengujian aktual dicatat setelah menjalankan Lighthouse dan k6 dalam kondisi yang konsisten.
