# Konut Fiyat Tahmini — Regresyon Modeli

Bu depo, konutun fiziksel, yaşamsal ve konum özelliklerinden hareketle tahmini piyasa fiyatını üreten uçtan uca **Makine Öğrenmesi Regresyon** çalışmasını içerir. Keşifsel veri analizi (EDA), birim ve özellik mühendisliği, `log1p` / `expm1` hedef dönüşümü, çoklu model karşılaştırması, görsel/tablo çıktıları ve kayıtlı tahmin hattı (`ev_fiyat_modeli.joblib`) tek bir akışta birleştirilmiştir.

## 1. Problem ve Amaç

### Problem Tanımı
Konut fiyatlaması tek bir değişkene indirgenemez; yaşam alanı, arsa büyüklüğü, oda/banyo dengesi, binanın yaşı, yenileme geçmişi ve bölge/posta kodu gibi etkenlerin doğrusal olmayan etkileşimiyle oluşur. Ham satış verilerinde ise hatalı veya sıfır fiyatlı kayıtlar (`price <= 0`), aşırı uç değerler ve farklı ölçü birimleri (`sqft` ve `m²`) doğrudan eğitilen modellerde sapma ve yüksek hata üretir.

### Model Ne İşe Yarar?
Bu model, verilen konut özelliklerine karşılık **beklenen fiyat aralığının merkezini (nokta tahmini)** hesaplar ve karar vericilere sayısal bir referans sunar. Ham veri temizliği ve `log1p` dönüşümü sayesinde uç satışların modeli tek başına domine etmesini engeller; `HistGB_Tuned` hattı ile mevcut özellik seti içinde en düşük `RMSE` (158.298) ve en yüksek gerçek fiyat $R^2$ (0,7017) değerine ulaşır.

### Nerelerde Yararlı Olur?
- **İlan ön değerleme ve fiyat kontrolü:** Emlak platformlarında veya bireysel satışlarda girilen bir ilanın piyasa ortalamasına göre fahiş mi yoksa makul mü olduğunu saniyeler içinde kıyaslamak.
- **Alıcı ve satıcı bütçe simülasyonu:** *"Oda sayısı artarsa, bodrum eklenirse veya yenileme yapılırsa tahmini fiyat nasıl değişir?"* gibi senaryolarda hızlı duyarlılık (what-if) analizi yapmak.
- **Portföy tarama ve önceliklendirme:** Çok sayıda konut kaydı arasından ilk eleme yapmak, veri kalitesi/anormallik kontrolü (örneğin tahminle aşırı kopuk kayıtları incelemeye alma) için karar destek katmanı sağlamak.
- **Akademik ve portföy sunumu:** Veri temizleme, özellik mühendisliği, `log1p`/`expm1` dönüşümü ve model karşılaştırmasını gösteren tekrarlanabilir bir referans mimari sunmak.
- **Uygulama / API entegrasyonu:** Kaydedilmiş `.joblib` hattı üzerinden web, mobil veya masaüstü bir arayüze gömülebilecek hafif bir fiyatlama servisi prototipi oluşturmak.

### Sınırlar ve Kullanılmaması Gereken Alanlar
- **Doğrudan banka ekspertizi / yasal değerleme:** Model 2014 dönemine ait bölgesel verilerle eğitilmiştir; güncel faiz, enflasyon, tapu/imar durumu ve iç mekân kalitesi gibi kritik sinyalleri kapsamaz.
- **Nadir ve ultra-lüks mülkler:** Uç değer kırpması ve `waterfront` / `view` gibi özel sinyallerin dışarıda bırakılması nedeniyle sahil villaları veya istisnai mimarilerde hata payı büyür.

### Proje Hedefleri
- Hatalı (`price <= 0`) ve uç değer kayıtları ayıklamak (`4.600` → `4.551` → `4.431` satır).
- `sqft` alanlarını `m²` birimine çevirmek ve yaş/alan/oda oranları türetmek.
- `Ridge`, `RandomForestRegressor`, `ExtraTreesRegressor` ve `HistGradientBoostingRegressor` modellerini `MAE`, `RMSE` ve $R^2$ ile karşılaştırmak.
- En iyi modeli kaydedip yeni ev girdileri için tahmin fonksiyonu sunmak.

## 2. Sistem ve Veri Akışı Diyagramı

```text
┌──────────────────────┐
│  data.csv (18 sütun) │
└──────────┬───────────┘
           ▼
┌───────────────────────────────────────────────────────────┐
│ Temizlik & Kapsam Filtresi                                │
│ - Hariç: date, waterfront, view, street, country          │
│ - price > 0 (4.551) -> Quantile kırpma (4.431 satır)      │
└──────────┬────────────────────────────────────────────────┘
           ▼
┌───────────────────────────────────────────────────────────┐
│ EDA & Özellik Mühendisliği                                │
│ - m² dönüşümleri (living, lot, above, basement)            │
│ - house_age, was_renovated, effective_age, oranlar        │
│ - statezip_code (5 haneli posta kodu)                     │
└──────────┬────────────────────────────────────────────────┘
           ▼
┌───────────────────────────────────────────────────────────┐
│ Ön İşleme & Hedef Dönüşümü                                │
│ - Sayısal: SimpleImputer(median) + StandardScaler         │
│ - Kategorik: SimpleImputer(most_frequent) + OneHotEncoder │
│ - Hedef: y_log = log1p(price)  |  Çıktı: expm1(pred)      │
└──────────┬────────────────────────────────────────────────┘
           ▼
┌───────────────────────────────────────────────────────────┐
│ Model Karşılaştırma (%80 Train / %20 Test)               │
│ Ridge | RandomForest | ExtraTrees | HistGB_Tuned          │
└──────────┬────────────────────────────────────────────────┘
           ▼
┌───────────────────────────────────────────────────────────┐
│ Çıktılar (outputs/)                                       │
│ eda_price_dist.png, eda_correlation.png,                  │
│ regression_results.png, model_comparison.csv,             │
│ ev_fiyat_modeli.joblib                                    │
└───────────────────────────────────────────────────────────┘
