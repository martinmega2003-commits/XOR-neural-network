import numpy as np

# Trénovací data pro XOR funkci
vstupy = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

vystupy = np.array([
    [0, 1],  # XOR(0, 0) = 0
    [1, 0],  # XOR(0, 1) = 1
    [1, 0],  # XOR(1, 0) = 1
    [0, 1]   # XOR(1, 1) = 0
])

learning_rate = 0.1
pocet_epoch = 10000

# Inicializace vah a biasů
np.random.seed(42)  # Pro konzistentní výsledky
vahy1 = np.random.rand(2, 2)  # Váhy mezi vstupní a skrytou vrstvou
bias1 = np.random.rand(2)     # Biasy pro skrytou vrstvu

vahy2 = np.random.rand(2, 2)  # Váhy mezi skrytou a výstupní vrstvou
bias2 = np.random.rand(2)     # Biasy pro výstupní vrstvu

# Aktivace

def relu(x):
    return np.maximum(0, x)

def derivace_relu(x):
    return np.where(x > 0, 1, 0)

def softmax(z):
    e_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e_z / np.sum(e_z, axis=1, keepdims=True)

# Ztrátová funkce

def cross_entropy_loss(y_pred, y_true):
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-9), axis=1))

# Dopředná fáze

def dopredu(x):
    skryta_vrstva = relu(np.dot(x, vahy1) + bias1)
    vystupni_vrstva = softmax(np.dot(skryta_vrstva, vahy2) + bias2)
    return skryta_vrstva, vystupni_vrstva

# Zpětná fáze

def dozadu(x, y_true, skryta_vrstva, vystupni_vrstva):
    # Chyba ve výstupní vrstvě
    delta_vystup = vystupni_vrstva - y_true

    # Gradienty pro druhou vrstvu
    dW2 = np.dot(skryta_vrstva.T, delta_vystup)
    dB2 = np.sum(delta_vystup, axis=0)

    # Chyba ve skryté vrstvě
    delta_skryta = np.dot(delta_vystup, vahy2.T) * derivace_relu(skryta_vrstva)

    # Gradienty pro první vrstvu
    dW1 = np.dot(x.T, delta_skryta)
    dB1 = np.sum(delta_skryta, axis=0)

    return dW1, dB1, dW2, dB2

# Trénování
for epoch in range(pocet_epoch):
    # Dopředná fáze
    skryta_vrstva, vystupni_vrstva = dopredu(vstupy)

    # Výpočet ztráty
    loss = cross_entropy_loss(vystupni_vrstva, vystupy)

    # Zpětná fáze
    dW1, dB1, dW2, dB2 = dozadu(vstupy, vystupy, skryta_vrstva, vystupni_vrstva)

    # Aktualizace vah a biasů
    vahy1 -= learning_rate * dW1
    bias1 -= learning_rate * dB1

    vahy2 -= learning_rate * dW2
    bias2 -= learning_rate * dB2

    # Tisk pokroku každých 1000 epoch
    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")
        print(f"vahy 1 jsou: {vahy1}")
        print(f"vahy 2 jsou: {vahy2}")
        print(f"biasy 1 jsou: {bias1}")
        print(f"biasy 2 jsou: {bias2}")

# Testování modelu
print("\nTrénink dokončen. Testujeme výsledky:")
_, final_outputs = dopredu(vstupy)
for i, (vstup, vystup, predikce) in enumerate(zip(vstupy, vystupy, final_outputs)):
    print(f"Vstup: {vstup}, Skutečný výstup: {vystup}, Predikce: {predikce.round(2)}")

# Uživatelský vstup
while True:
    user_input = input("Zadejte vstupy (např. 1 0) nebo 'konec' pro ukončení: ")
    if user_input.lower() == 'konec':
        break
    try:
        user_input = np.array(list(map(int, user_input.split()))).reshape(1, -1)
        if user_input.shape[1] != 2:
            print("Zadejte přesně dva vstupy (0 nebo 1).")
            continue
        _, user_output = dopredu(user_input)
        print(f"Predikce: {user_output.round(2)}")
    except ValueError:
        print("Neplatný vstup. Zadejte dvě čísla oddělená mezerou.")

