import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Veri Setini Yükleme

file_name = "diabetes.csv" 
df = pd.read_csv(file_name)

# 2. Veri Temizleme (Data Cleaning)
# Eksik veri içeren satırları temizliyoruz. (İhtiyaca göre doldurma işlemi de yapılabilir).
df = df.dropna()

# Bağımsız değişkenler (X) ve Bağımlı değişken (y - Tahmin edilecek hastalık durumu)

X = df.drop('Outcome', axis=1)
y = df['Outcome']

# 3. Veriyi Eğitim ve Test Olarak Bölme (Train/Test Split)
# Verinin %80'i eğitim, %20'si test için ayrılır.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Özellik Ölçeklendirme (Feature Scaling)
# Farklı birimlerdeki verileri aynı ölçeğe getirerek algoritmaların daha sağlıklı çalışmasını sağlarız.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Modelleri Tanımlama ve Eğitme (Model Selection & Training)
# Seçilen algoritmalar: Random Forest ve Support Vector Machine (SVM)
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Support Vector Machine (SVM)": SVC(random_state=42)
}

print("--- Model Değerlendirme Sonuçları ---\n")

# Her bir modeli sırasıyla eğitip test ediyoruz
for name, model in models.items():
    # Modeli aynı eğitim verisiyle eğit
    model.fit(X_train_scaled, y_train)
    
    # Görülmemiş test verisi üzerinde tahmin yap
    y_pred = model.predict(X_test_scaled)
    
    # Performans metriklerini hesapla ve yazdır
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Model: {name}")
    print(f"Accuracy Score: {acc:.4f}")
    print(f"Confusion Matrix:\n{cm}\n")
    print("-" * 35 + "\n")

"""
--- SONUÇ VE YORUM ---
Bu veri setinde [KAZANAN MODELİN ADI] modeli, [DİĞER MODELİN ADI] modeline göre daha yüksek bir Accuracy Score elde etmiştir. 
Bunun temel nedeni, hastalık verisindeki [Örn: doğrusal olmayan / karmaşık / çok boyutlu] özellik ilişkilerini [KAZANAN MODELİN ADI] algoritmasının daha iyi yakalayabilmesidir. Ayrıca Confusion Matrix'e baktığımızda, [KAZANAN MODEL] algoritmasının False Negative (Hastalığı olup da yok denenler) oranını daha düşük tuttuğunu görüyoruz, bu da tıbbi bir teşhis modelinde kritik bir avantajdır.
"""