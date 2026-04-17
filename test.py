from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import numpy as np

# Eingabe: Geschwindigkeit
x = np.array([[10], [20], [30], [40]])

# Ausgabe: Bremsweg
y = np.array([5, 20, 45, 80])

# Schritt 1: Polynomielle Features erzeugen (x² wird hinzugefügt)
poly = PolynomialFeatures(degree=2)
x_poly = poly.fit_transform(x)

# Schritt 2: Modell erstellen
model = LinearRegression()

# Schritt 3: Modell trainieren
model.fit(x_poly, y)

# Schritt 4: Neue Eingabe (z. B. 50 km/h)
new_speed = np.array([[50]])
new_speed_poly = poly.transform(new_speed)

# Schritt 5: Vorhersage berechnen
prediction = model.predict(new_speed_poly)

print("Vorhergesagter Bremsweg:", prediction)