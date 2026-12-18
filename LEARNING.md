# LEARNING — GoNB ile Naive Bayes öğrenme rehberi

Bu doküman projedeki kavramları, alınan mimari kararları ve nedenlerini anlatır; sonunda alıştırmalar ve mülakat soruları vardır.

## 1. Kavramlar

### Bayes teoremi ve "naive" varsayım
Bir mesajın `spam` olma olasılığını bilmek istiyoruz:

```
P(sınıf | kelimeler) ∝ P(sınıf) · Π P(kelime_i | sınıf)
```

- `P(sınıf)` **önsel (prior)**: eğitimdeki belge oranı.
- `P(kelime | sınıf)` **olabilirlik (likelihood)**: o sınıftaki toplam kelime içinde bu kelimenin payı.
- **Naive** varsayım: kelimeler, sınıf bilindiğinde birbirinden bağımsızdır. Gerçekte yanlıştır ("free" ve "prize" birlikte gelir) ama çarpımı mümkün kılar ve pratikte şaşırtıcı derecede iyi çalışır. Olasılıkların *değerleri* kalibre olmayabilir, fakat *sıralama* genelde doğrudur.

### Bag-of-words ve tokenization
Metin, kelime sayımlarına indirgenir; sıra bilgisi atılır. Tokenizer'daki her karar modeli etkiler:
küçük harfe çevirme, noktalama temizliği, 2 karakterden kısa tokenları atma, küçük bir stop-word listesi.
Bilerek `you`, `your`, `now` gibi spam sinyali taşıyan kelimeleri stop-word yapmadık.

### Laplace yumuşatma
Bir kelime bir sınıfta hiç görülmediyse `P = 0` olur ve tüm çarpım sıfırlanır. Çözüm:

```
P(w | c) = (count(c, w) + α) / (toplam_c + α · V)
```

`V` sözlük büyüklüğü, `α = 1` klasik "add-one"dır. `α` küçüldükçe model eğitim verisine daha çok güvenir (overfitting riski), büyüdükçe tüm sınıflara doğru düzleşir.

### Log uzayı ve underflow
Yüzlerce 0.01'lik olasılığı çarpmak `float64`'ün alabileceği en küçük değerin (~1e-308) altına düşer ve sonuç 0 olur. Bunun yerine **logaritmaları toplarız**. Son adımda olasılıklara dönmek için **log-sum-exp hilesi** kullanırız: en büyük log skoru çıkarıp `exp` alırız (`nb.normalize`). `TestPredictLongDocumentDoesNotUnderflow` 10.000 tokenlık belgeyle bunu kanıtlar.

### Train/test ayrımı ve metrikler
Modeli eğitildiği veriyle test etmek ezberi ölçer (overfitting). Bu yüzden veri ayrılır.
- **Accuracy**: doğru tahmin oranı. Sınıflar dengesizse yanıltıcıdır (%95 ham olan veride "hep ham" %95 tutar).
- **Precision**: "spam dediklerimin kaçı gerçekten spam?" → `TP / (TP + FP)`
- **Recall**: "gerçek spamların kaçını yakaladım?" → `TP / (TP + FN)`
- **F1**: ikisinin harmonik ortalaması.
- **Confusion matrix**: satırlar gerçek, sütunlar tahmin; hata türlerini gösterir.

### Çapraz doğrulama (k-fold)
48 mesajlık veride %30'luk test kümesi yalnızca ~14 mesajdır; tek bir yanlış tahmin accuracy'yi yaklaşık 7 puan oynatır ve sonuç seed'e bağlıdır. **k-fold** veriyi `k` parçaya böler; her turda bir parça test, kalanlar eğitim olur. Böylece her mesaj tam bir kez test edilir ve `k` ayrı skor elde edilir.
- **Ortalama ± standart sapma**: ortalama beklenen performansı, sapma sonucun bölmeye ne kadar duyarlı olduğunu gösterir. İki `--alpha` değeri arasındaki fark sapmanın içinde kalıyorsa gerçek bir fark olduğunu iddia edemeyiz.
- **Havuzlanmış (pooled) confusion matrix**: fold matrisleri toplanır (`Confusion.Merge`) ve tüm veri için tek rapor çıkar.
- **Katmanlı (stratified) fold**: her sınıf fold'lara dengeli dağıtılır, böylece her fold'da hem spam hem ham bulunur. Sınıflar karıştırılıp (seed'li) sırayla fold'lara "dağıtılır"; sayaç sınıflar arasında devam ettiği için fold boyutları en fazla 1 farklı olur.
- **Veri sızıntısı (data leakage)**: her fold'da model sıfırdan eğitilir; test parçası eğitime hiç girmez.

## 2. Mimari kararlar ve nedenleri

| Karar | Neden |
| --- | --- |
| `nb` paketi sadece `[]string` token bilir | Matematik, metin işlemeden bağımsız test edilir; tokenizer değişince model kodu değişmez. |
| `internal/` altında paketler | Dış projelerin bu API'ye bağımlı olmasını engeller; serbestçe refactor edebiliriz. |
| `cmd/gonb/main.go` sadece `cli.Run` çağırır | `os.Exit`, `os.Stdin` gibi global şeyler testi zorlaştırır. `Run(args, stdin, stdout, stderr) int` tamamen test edilebilir. |
| Modelde yalnızca sayımlar saklanır, türetilen değerler yüklemede hesaplanır (`prepare`) | Tek doğruluk kaynağı: tutarsız dosya oluşması zorlaşır; JSON küçük ve okunabilir kalır. |
| JSON'da `version` alanı, `DisallowUnknownFields`, artık veri kontrolü, sayı doğrulaması | Bozuk/eski dosya sessizce yanlış sonuç vermesin; açık hata versin. |
| `SaveFile` geçici dosya + `rename` | Yazma sırasında çökerse eski model bozulmaz (atomik yazma). |
| Stratified split + sabit seed | Küçük veride bile her sınıf test setinde temsil edilir; sonuçlar tekrarlanabilir. Sınıf anahtarları sıralanır, çünkü Go'da map iterasyon sırası rastgeledir. |
| `dataset.Folds` ayrı bir fonksiyon, `cv` fold'ları eğitim/test olarak yeniden birleştirir | Bölme mantığı model ve CLI'dan bağımsız test edilir (bölüm, determinizm, katmanlama, girdiyi değiştirmeme). |
| `cv` confusion matrix'i tüm verinin etiketleriyle kurar, fold modelinin sınıflarıyla değil | Tek örnekli bir sınıf bir fold'un eğitiminden düşerse model onu hiç bilmez; bu durum çökme yerine "yanlış sınıflama" olarak sayılır. |
| Fold sonuçlarında örneklem standart sapması (n−1) | `k` küçüktür; n−1 (Bessel düzeltmesi) sapmayı olduğundan düşük göstermez. |
| Bilinmeyen tokenlar yok sayılır | Eğitimde hiç görülmeyen kelime hakkında model bir şey öğrenmemiştir; yumuşatma onu sınıflar arasında sahte fark yaratmaya iterdi. |
| `I` ve `İ` ikisi de `i` olur | Karışık İngilizce/Türkçe veride tutarlı katlama, dilbilgisel doğruluktan daha önemli. Bedeli: BÜYÜK HARFLİ Türkçe "KIZ" → "kiz". |
| Hata durumlarında sentinel error + `errors.Is` | Çağıran taraf ve testler hata türünü metne bakmadan ayırt eder. |
| Sadece standart kütüphane | Algoritmayı gizleyen kütüphane yok; mülakatta her satırı açıklayabilirsin. |

## 3. Kodda nereye bakmalı

- Eğitim ve olasılık hesabı: `internal/nb/model.go` → `Train`, `Predict`, `normalize`, `Explain`
- JSON şeması, doğrulama, atomik kayıt: `internal/nb/persist.go` → `Load`, `validate`, `SaveFile`
- Tokenization: `internal/tokenizer/tokenizer.go` → `Tokenize`, `lowerRune`
- CSV okuma, stratified split ve k-fold: `internal/dataset/dataset.go` → `LoadCSV`, `Split`; `internal/dataset/folds.go` → `Folds`
- Metrikler: `internal/eval/eval.go` → `Metrics`, `WriteReport`; `internal/eval/aggregate.go` → `Merge`, `MeanStd`
- Alt komutlar ve çıkış kodları: `internal/cli/cli.go` → `Run`, `runCV`
- Golden-file testi: `internal/nb/persist_test.go` → `TestSaveGolden` ve `internal/nb/testdata/`
- Elle doğrulanabilir mini veri seti: `internal/nb/model_test.go` → `tinyExamples` (sayıları kağıtta hesaplayabilirsin)

## 4. Alıştırmalar

1. **(Kolay)** `tokenizer` stop-word listesine birkaç kelime ekle ve `TestTokenize` tablosuna bunu doğrulayan satırlar yaz. Sonra `gonb cv` sonuçlarının nasıl değiştiğine bak.
2. **(Kolay-Orta)** `gonb cv --alpha 0.1`, `1` ve `5` değerleriyle çalıştır. Ortalama accuracy farkı standart sapmadan büyük mü? Aynı denemeyi `gonb eval` ile farklı `--seed` değerleriyle yap ve iki yöntemin ne kadar tutarlı olduğunu karşılaştır.
3. **(Orta)** `predict` komutuna `--json` bayrağı ekle: çıktı `{"label": "...", "scores": [...]}` olsun. CLI testi yaz.
4. **(Orta-Zor)** Tokenizer'a bigram özelliği ekle ("free prize" → `free_prize`). Bunu `Tokenizer` seçeneği yap, `cv` ile accuracy farkını ölç. Neden küçük veride bigram'ın yardımcı olmayabileceğini açıkla (seyreklik / sparsity).
5. **(Zor)** `Model.Update(examples)` ekleyerek çevrimiçi öğrenmeyi uygula ve "baştan eğit" ile "güncelle" sonuçlarının aynı olduğunu bir testle kanıtla. Sonra `cv` çıktısına sınıf başına macro/micro F1 raporu ekle.
6. **(Zor)** `dataset.Folds` katmanlı ama tekrarlı değil. `cv`'ye `--repeats` ekle: farklı seed'lerle k-fold'u tekrarla ve ortalamayı raporla. Neden standart sapma tahmini daha güvenilir olur?

## 5. Mülakat soruları

1. **Naive Bayes neden "naive"? Varsayım yanlışken neden çalışır?**
   İpucu: koşullu bağımsızlık; sınıflandırma için olasılıkların tam doğruluğu değil, doğru sınıfın en yüksek skoru alması yeterli; düşük varyans / az veriyle iyi genelleme.
2. **Laplace yumuşatma olmazsa ne olur? `α` değerini nasıl seçersin?**
   İpucu: sıfır olasılık tüm çarpımı sıfırlar; `α` bir hiperparametredir, doğrulama kümesi veya çapraz doğrulama (`gonb cv`) ile seçilir.
3. **Neden log olasılıkları toplayıp çarpmıyoruz? Log skorlardan gerçek olasılığı nasıl elde edersin?**
   İpucu: underflow; log-sum-exp ve maksimum çıkarma; sonuçta toplam 1 olur.
4. **%98 accuracy elde ettin ama veride %98 ham var. Modelin iyi olduğunu söyleyebilir misin? Hangi metriklere bakarsın?**
   İpucu: sınıf dengesizliği; spam için precision/recall/F1, confusion matrix; yanlış pozitifin (önemli mailin spam sanılması) maliyeti.
5. **Modeli JSON olarak sakladın. Format değişirse eski dosyalar ne olur? Atomik yazmayı neden yaptın?**
   İpucu: `version` alanı ve açık hata; geçici dosya + rename ile yarım yazılmış model riskini yok etme; `DisallowUnknownFields` ile bozuk dosyayı erken yakalama.
6. **Neden tek bir train/test ayrımı yerine k-fold kullanırsın? `k`'yı nasıl seçersin ve k = n (leave-one-out) ne zaman mantıklı?**
   İpucu: küçük test kümesinin yüksek varyansı; k büyüdükçe eğitim kümesi büyür (düşük yanlılık) ama maliyet artar ve fold'lar birbirine benzer; hiperparametre seçimi ile son performans tahminini aynı çapraz doğrulamada yapmanın iyimser sonuç vereceği (iç içe CV).
