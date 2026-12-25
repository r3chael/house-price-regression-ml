# Konut Fiyat Tahmini — Regresyon Modeli

Bu depo, konut özelliklerinden ev fiyatı tahmini yapmak amacıyla geliştirilmiş uçtan uca **Makine Öğrenmesi Regresyon** çalışmasını içerir. Çalışma; keşifsel veri analizi (EDA), birim dönüşümü, özellik mühendisliği, `log1p` / `expm1` hedef dönüşümü, çoklu model karşılaştırması ve tahmin (inference) çıktılarından oluşur.

## 1. Problem ve Amaç
Ev fiyatları yalnızca oda sayısı veya metrekareyle değil; konum, yapı yaşı, yenileme durumu ve arsa-yapı dengesi gibi doğrusal olmayan faktörlerle şekillenir. Bu projenin amacı:
- Hatalı (`price <= 0`) ve aşırı uç satış kayıtlarını temizlemek,
- Fitkare (`sqft`) alanları metrekareye (`m²`) çevirip alan/yaş oranları türetmek,
- `Ridge`, `RandomForestRegressor`, `ExtraTreesRegressor` ve `HistGradientBoostingRegressor` modellerini `MAE`, `RMSE` ve $R^2$ metrikleriyle kıyaslamak,
- En yüksek gerçek fiyat başarısını veren modeli kaydedip örnek tahmin üretmektir.

## 2. Proje Akış Diyagramı

```text
data.csv (4.600 satır)
   │
   ▼
Veri Temizleme (date, waterfront, view, street, country hariç; price > 0 -> 4.551; outlier -> 4.431)
   │
   ▼
EDA & Özellik Mühendisliği (m² dönüşümü, house_age, effective_age, living_to_lot_ratio, statezip_code)
   │
   ▼
Ön İşleme (Median Imputer + StandardScaler | Most Frequent Imputer + OneHotEncoder) + log1p(price)
   │
   ▼
Model Karşılaştırması (Ridge, RandomForest, ExtraTrees, HistGB_Tuned)
   │
   ▼
En İyi Model (HistGB_Tuned) -> outputs/ (grafikler, CSV, ev_fiyat_modeli.joblib) -> expm1 Fiyat Tahmini
