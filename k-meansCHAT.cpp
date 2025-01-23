#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;
using namespace cv;

// Funzione generica per segmentazione k-means
Mat kMeansSegmentation(Mat src, int k, double thresh, bool isGrayScale) {
    
    Mat out = src.clone();
    srand(time(NULL)); // Inizializza il generatore di numeri casuali
    // Inizializza i centri casualmente scegliendo valori dall'immagine
    vector<Vec3b> centers(k, 0);
    for (int i = 0; i < k; i++) {
        int randomRow = rand() % src.rows;
        int randomCol = rand() % src.cols;
        centers[i] = isGrayScale ? Vec3b(src.at<uchar>(randomRow, randomCol), 0, 0) : src.at<Vec3b>(randomRow, randomCol);
    }

    // Variabili per monitorare il cambiamento dei centri
    vector<Vec3d> oldMean(k, 0), newMean(k, 0);
    vector<vector<Point>> cluster(k); // vettore di vettore dove il vettore estrerno memorizza i cluster creati e quello interno i punti del cluster
    bool isChanged = true;

    while (isChanged) {
        isChanged = false;

        // Reset dei valori dei cluster e dei centri
        for (int i = 0; i < k; i++) {
            oldMean[i] = newMean[i];
            newMean[i] = 0;
            cluster[i].clear();
        }

        // Assegna ciascun pixel al centro più vicino
        for (int x = 0; x < src.rows; x++) {
            for (int y = 0; y < src.cols; y++) {
                Vec3b pixel = isGrayScale ? Vec3b(src.at<uchar>(x, y), 0, 0) : src.at<Vec3b>(x, y);
                double minDistance = DBL_MAX;
                int minIndex = 0;

                for (int i = 0; i < k; i++) {
                    Vec3d diff = Vec3d(pixel) - Vec3d(centers[i]);
                    double distance = norm(diff);

                    if (distance < minDistance) {
                        minDistance = distance;
                        minIndex = i;
                    }
                }
                cluster[minIndex].push_back(Point(x, y));
            }
        }

        // Aggiorna i centri calcolando la media dei pixel in ogni cluster
        for (int i = 0; i < k; i++) {
            // Itera attraverso tutti i punti nel cluster i-esimo
            for (const Point& p : cluster[i]) {
                // Ottiene il valore del pixel dal punto corrente
                Vec3b pixel = isGrayScale ? Vec3b(src.at<uchar>(p.x, p.y), 0, 0) : src.at<Vec3b>(p.x, p.y);
                // Aggiunge il valore del pixel alla somma dei valori dei pixel del cluster
                newMean[i] += Vec3d(pixel);
            }

            // Se il cluster non è vuoto, calcola la media dei valori dei pixel
            if (!cluster[i].empty()) 
                newMean[i] /= static_cast<double>(cluster[i].size());
            
            // Aggiorna il centro del cluster con la nuova media calcolata
            centers[i] = Vec3b(newMean[i]);
        }

        // Controlla se i centri sono cambiati abbastanza
        for (int i = 0; i < k; i++) {
            if (norm(newMean[i] - oldMean[i]) > thresh) {
                isChanged = true;
                break;
            }
        }
    }

    // Crea l'immagine di output
    
    for (int i = 0; i < k; i++) {
        for (const Point& p : cluster[i]) {
            if (isGrayScale) {
                out.at<uchar>(p.x, p.y) = centers[i][0];
            } else {
                out.at<Vec3b>(p.x, p.y) = centers[i];
            }
        }
    }

    return out;
}

int main() {
    // Carica le immagini
    Mat imgGray = imread("../images/mountains.png", IMREAD_GRAYSCALE);
    Mat imgRGB = imread("../images/lenna.jpg", IMREAD_COLOR);

    if (imgGray.empty() || imgRGB.empty()) {
        cout << "Error reading image" << endl;
        return -1;
    }

    // Applica la segmentazione k-means
    Mat kMeansGray = kMeansSegmentation(imgGray, 3, 0.01, true);
    Mat kMeansColor = kMeansSegmentation(imgRGB, 8, 0.01, false);

    // Mostra le immagini originali e segmentate
    imshow("Original Gray", imgGray);
    imshow("K-Means Gray", kMeansGray);
    imshow("Original RGB", imgRGB);
    imshow("K-Means RGB", kMeansColor);

    waitKey(0);
    return 0;
}
