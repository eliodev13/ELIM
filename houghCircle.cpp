#include <stdio.h>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Funzione che verifica i voti accumulati per ciascun possibile cerchio
// e disegna i cerchi sull'immagine di output se superano una certa soglia.
Mat checkVotesAndDrawCircle(Mat src, Mat edges, Mat votes, int minRadius, int maxRadius, int voteThresholding) {
    Mat out = src.clone(); // Crea una copia dell'immagine di input per non modificarla.

    // Itera su tutti i raggi possibili.
    for (int radius = minRadius; radius <= maxRadius; radius++) {
        // Scansiona tutti i pixel dell'immagine.
        for (int b = 0; b < edges.rows; b++) {
            for (int a = 0; a < edges.cols; a++) {
                // Controlla se i voti accumulati per il centro (a, b) e il raggio corrente superano la soglia.
                if (votes.at<uchar>(b, a, radius - minRadius) > voteThresholding) {
                    // Disegna un piccolo cerchio per indicare il centro rilevato. 
                    circle(out, Point(a, b), 3, Scalar(0), 2);
                    // Disegna il cerchio con il raggio rilevato.
                    circle(out, Point(a, b), radius, Scalar(0), 2);
                }
            }
        }
    }

    return out; // Restituisce l'immagine con i cerchi disegnati.
}

// Funzione che implementa la trasformata di Hough per rilevare cerchi.
Mat houghCircle(Mat src, int lowThresholding, int highThresholding, int voteThresholding, int minRadius, int maxRadius) {
    // Crea una matrice a 3 dimensioni per accumulare i voti (rows x cols x raggi).
    int sizes[] = { src.rows, src.cols, maxRadius - minRadius + 1 };
    Mat votes = Mat::zeros(3, sizes, CV_8U); // Inizializza la matrice dei voti a zero.

    Mat gauss, edges;
    // Applica un filtro Gaussiano per ridurre il rumore.
    GaussianBlur(src, gauss, Size(7, 7), 0, 0);
    // Applica l'algoritmo di Canny per rilevare i bordi.
    Canny(gauss, edges, lowThresholding, highThresholding);

    // Itera sui pixel dell'immagine dei bordi.
    for (int x = 0; x < edges.rows; x++) {
        for (int y = 0; y < edges.cols; y++) {
            if (edges.at<uchar>(x, y) == 255) { // Se il pixel appartiene a un bordo.
                // Itera sui raggi possibili.v
                for (int radius = minRadius; radius <= maxRadius; radius++) {
                    // Itera su angoli da 0 a 360 gradi.
                    for (int theta = 0; theta < 360; theta++) {
                        // Calcola le coordinate del centro ipotetico.
                        int a = y - radius * cos(theta * CV_PI / 180);
                        int b = x - radius * sin(theta * CV_PI / 180);

                        // Se le coordinate del centro sono valide, incrementa i voti.
                        if (a >= 0 && a < edges.cols && b >= 0 && b < edges.rows) {
                            votes.at<uchar>(b, a, radius - minRadius)++;
                        }
                    }
                }
            }
        }
    }

    // Chiama la funzione per verificare i voti e disegnare i cerchi.
    Mat out = checkVotesAndDrawCircle(src, edges, votes, minRadius, maxRadius, voteThresholding);

    return out; // Restituisce l'immagine con i cerchi rilevati.
}

int main() {
    // Carica un'immagine in scala di grigi.
    Mat imgForHoughCircles = imread("../images/coins.png", IMREAD_GRAYSCALE);
    
    if (imgForHoughCircles.empty()) { // Controlla se l'immagine è stata caricata correttamente.
        cout << "Error reading image" << endl;
        exit(-1); // Esce dal programma con un codice di errore.
    }

    // Applica la trasformata di Hough per rilevare cerchi.
    Mat houghCirclesImg = houghCircle(imgForHoughCircles, 150, 230, 140, 40, 90);

    // Mostra l'immagine risultante con i cerchi rilevati.
    imshow("hough circles", houghCirclesImg);

    waitKey(0); // Aspetta che l'utente prema un tasto prima di chiudere la finestra.

    return 0; // Termina il programma.
}
