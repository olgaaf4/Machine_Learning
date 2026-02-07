import numpy as np
from keras.datasets import mnist
from keras.utils import to_categorical
# najpierw biasy i wagi są losowe - sieć dostosowuje je sama w trakcie nauki

# pobranie i przygotowanie danych
def dane_mnist():
    (x_treningowy, y_treningowy),(x_testowy,y_testowy) = mnist.load_data()
    x_treningowy_r = x_treningowy.reshape(60000,784)
    x_testowy_r = x_testowy.reshape(10000,784)
    x_testowy_r = x_testowy_r/255
    x_treningowy_r = x_treningowy_r/255
    liczba_klas = 10
    # zmianiemy wartości od 0 do 9 na prawdopodobieństwo
    y_testowy = to_categorical(y_testowy,liczba_klas)
    y_treningowy = to_categorical(y_treningowy, liczba_klas)
    return((x_treningowy_r, y_treningowy), (x_testowy_r,y_testowy))

# funkcje aktywacji
def ReLU(a, pochodna = False):
    if pochodna == False:
        return(np.maximum(0,a))
    return (a>0).astype(float) # zmienia true na 1 i false na 0

def softmax(a):
    # a = a - np.max(a, axis=1,keepdims=True)
    a_exp = np.exp(a)
    return(a_exp/np.sum(a_exp, axis=1,keepdims=True))

def entropia(Y, test):
    epsilon=1e-12
    Y=np.clip(Y,epsilon,1-epsilon) # "przycina" nam Y do tego zakresu
    return(-np.sum(test*np.log(Y))/Y.shape[0])

# n - rozmiar (liczba neuronów)
class warstwy():
    def __init__(self, n, funkcja_aktywacji = ReLU):
        self.n = n # przekazana l.neuronow
        self.funkcja_aktywacji = funkcja_aktywacji

    def wejsciowa(self, dane):
        self.wartosci = dane 

    def inicjacja(self, liczba_neuronow_poprzedniej):
        self.wagi = np.random.normal(0,np.sqrt(2/liczba_neuronow_poprzedniej),size = (liczba_neuronow_poprzedniej+1, self.n)) # jedna kolumna jako biasy
        
    def wprzod(self, X):
        jedynki = np.ones((X.shape[0],1))
        X_bias = np.hstack((X, jedynki))
        self.z = np.dot(X_bias, self.wagi)
        wynik = self.funkcja_aktywacji(self.z)
        self.wartosci = wynik
        return(self.wartosci)

    def wstecz_ukryta(self, pochodna_nastepnej,X, krok): #krok do gradientu (wzor: krok*gradient)
        jedynki = np.ones((X.shape[0],1))
        X_bias = np.hstack((X, jedynki))
        #Chcemy policzyć pochodna f. kosztu po wagach, z reguły łańcuhowej pochodna L po wagach to pochodna L po z 
        #pomnożnone przez pochodną z po wagach. (dz/dw to X transponowane tu)
        # teraz dL/dz = dL/da * da/dz, da- poch f.aktyw
        pochodna_f_akt = self.funkcja_aktywacji(self.z, pochodna=True)  # da/dz
        # dL/da to pochodna nastepnej
        self.poch_L_po_z = pochodna_nastepnej*pochodna_f_akt 
        gradient = X_bias.T @ self.poch_L_po_z # gradient pochodna po wagach
        pochodna_wstecz = self.poch_L_po_z @ self.wagi[:-1,:].T # przekazujemy bez biasu
        self.wagi = self.wagi - krok*gradient
        return(pochodna_wstecz)
    
    def wstecz_wyjsciowa(self, test,  X, krok):
        jedynki = np.ones((X.shape[0],1))
        X_bias = np.hstack((X, jedynki))
        self.poch_L_po_z = (self.wartosci-test)/len(test)
        gradient = X_bias.T @ self.poch_L_po_z # gradient pochodna po wagach
        pochodna_wstecz = self.poch_L_po_z @ self.wagi[:-1,:].T # przekazujemy bez biasu
        self.wagi = self.wagi - krok*gradient
        return(pochodna_wstecz)

class siec_neuronowa():

    def __init__(self, lista_warstw):
        l_neuronow = lista_warstw[0].n
        self.lista_warstw = []

        # inicjujemy sieć
        for i in lista_warstw:
            i.inicjacja(l_neuronow)
            self.lista_warstw.append(i)
            l_neuronow = i.n

    def predict(self, X):
        self.lista_warstw[0].wejsciowa(X)
        sygnal = self.lista_warstw[0].wartosci
        for i in range(1, len(self.lista_warstw)):
            self.lista_warstw[i].wprzod(sygnal)
            sygnal = self.lista_warstw[i].wartosci
        return(sygnal)

    def fit(self, X, Y, krok=0.1, epoka=20, batch_roz=100):
        n = X.shape[0] # ile danych treningowych
        testy=[]
        for i in range(1,epoka+1):
            U = n//batch_roz # ile batchy możemy utworzyć (dzielenie całkowite)
            indeksy= np.random.permutation(n)
            print(f"epoka: {i}")
            for j in range(U):
                batch = indeksy[j*batch_roz:(j+1)*batch_roz]
                Xb = X[batch,:]
                Yb = Y[batch,:]

                self.predict(Xb)
                poch_ost = self.lista_warstw[-1].wstecz_wyjsciowa(Yb,self.lista_warstw[-2].wartosci, krok)
                for k in range(len(self.lista_warstw)-2,0,-1):
                    poch_ost = self.lista_warstw[k].wstecz_ukryta(poch_ost,self.lista_warstw[k-1].wartosci, krok)
            Y_przew =self.predict(X)
            f_straty =  entropia(Y_przew,Y)
            print(f"funkcja straty:{f_straty}")

def main():
    siec = siec_neuronowa([warstwy(n=784), warstwy(n=50), warstwy(n=20), warstwy(n=10,funkcja_aktywacji=softmax)])
    (x_treningowy, y_treningowy),(x_testowy,y_testowy) = dane_mnist()
    siec.fit(x_treningowy,y_treningowy, krok=0.01)
    y_pred = np.argmax(siec.predict(x_testowy),axis=1)# zwraca przewidziane wartości w wektorze 1-kol
    y_prawd = np.argmax(y_testowy,axis=1)

    ile=0

    for i in range(0,len(y_pred)):
        if y_pred[i] == y_prawd[i]:
            ile = ile+1
        else:
            print("-----")
        print(f"przewidziane:{y_pred[i]}, prawdziwe: {y_prawd[i]}")
    print(f"poprawnosc: {ile/len(y_pred)}")

if __name__=="__main__":
    main()
    
    