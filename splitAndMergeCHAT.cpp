#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Struttura per un nodo dell'albero di segmentazione
struct TNode {
    Rect region;              // Regione dell'immagine
    vector<TNode*> children;  // Bimbi del nodo (in caso di suddivisione)
    double stdDev = 0, mean = 0; // Media e deviazione standard della regione

    // Costruttore per inizializzare la regione del nodo
    TNode(Rect r) : region(r) {}
};

// Funzione ricorsiva per suddividere l'immagine in più nodi
TNode* split(Mat src, Rect region, double th, int minWidth) {
    TNode* node = new TNode(region); // Creazione di un nuovo nodo
    Scalar mean, stdDev;
    // Calcolo della media e della deviazione standard per la regione
    meanStdDev(src(region), mean, stdDev);
    node->mean = mean[0];   // Imposta la media per il nodo
    node->stdDev = stdDev[0]; // Imposta la deviazione standard per il nodo

    // Se la regione è abbastanza larga e la deviazione standard è alta, suddividiamo ulteriormente
    if (region.width > minWidth && node->stdDev > th) {
        int half = region.width / 2; // Dividiamo la regione a metà
        // Ricorsivamente suddividiamo la regione in 4 quadranti
        node->children = {
            split(src, Rect(region.x, region.y, half, half), th, minWidth),          // Quadrante superiore sinistro
            split(src, Rect(region.x, region.y + half, half, half), th, minWidth),    // Quadrante inferiore sinistro
            split(src, Rect(region.x + half, region.y, half, half), th, minWidth),    // Quadrante superiore destro
            split(src, Rect(region.x + half, region.y + half, half, half), th, minWidth) // Quadrante inferiore destro
        };
    }
    return node; // Restituisce il nodo con eventuali suddivisioni
}

// Funzione ricorsiva per unire (merge) i nodi suddivisi in un'immagine segmentata
void merge(TNode* node, Mat& segmented, double th) {
    // Se il nodo non ha figli o la deviazione standard è sufficientemente bassa, uniamo (merge)
    if (node->children.empty() || node->stdDev <= th) {
        segmented(node->region).setTo((int)node->mean); // Assegna il valore medio alla regione
    } else {
        // Altrimenti, per ogni figlio, chiamiamo ricorsivamente la funzione di merge
        for (TNode* child : node->children) {
            merge(child, segmented, th);
        }
    }
}

// Funzione principale di suddivisione e unione
Mat splitAndMerge(Mat src, double th, int minWidth) {
    // Imposta la dimensione dell'immagine come una potenza di 2
    int size = 1 << ((int)log2(min(src.cols, src.rows))); // Calcola la dimensione come potenza di 2
    Mat cropped = src(Rect(0, 0, size, size)).clone(); // Croppa l'immagine alla dimensione calcolata
    GaussianBlur(cropped, cropped, Size(5, 5), 0); // Applica un filtro GaussianBlur per smussare l'immagine

    // Avvia la suddivisione ricorsiva dell'immagine
    TNode* root = split(cropped, Rect(0, 0, size, size), th, minWidth);
    
    // Creiamo un'immagine vuota per contenere il risultato segmentato
    Mat segmented = Mat::zeros(cropped.size(), cropped.type());
    // Eseguiamo il merge dell'immagine segmentata
    merge(root, segmented, th);

    return segmented; // Restituisce l'immagine segmentata
}

int main() {
    // Carica l'immagine in scala di grigi
    Mat img = imread("../images/cameraman.tif", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cerr << "Error reading image" << endl; // Gestisce l'errore se l'immagine non viene caricata
        return -1;
    }

    // Eseguiamo il processo di split-and-merge sull'immagine
    Mat result = splitAndMerge(img, 8, 6); // Utilizziamo una deviazione standard di soglia di 8 e larghezza minima di 6
    // Mostriamo l'immagine originale e il risultato segmentato
    imshow("Original", img);
    imshow("Split and Merge", result);
    waitKey(0); // Attende una pressione di tasto prima di chiudere le finestre

    return 0;
}
