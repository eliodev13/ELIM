#include <opencv2/opencv.hpp>
#include <iostream>
#include <stack>

using namespace std;
using namespace cv;

Mat grow(Mat src, Mat out, Mat mask, Point seed, int thresh) {

	Point pointShift[8] = {
		Point(-1,-1), Point(-1,0), Point(-1,1),
		Point(0,-1), Point(0,1),
		Point(1,-1), Point(1,0), Point(1,1)
	};

	stack<Point> pointStack;
	pointStack.push(seed);

	while (!pointStack.empty()) {
		Point center = pointStack.top();
		mask.at<uchar>(center) = 1;
		pointStack.pop();

		for (int i = 0; i < 8; i++) {
			Point estimatedPoint = center + pointShift[i];

			if (estimatedPoint.x < 0 || estimatedPoint.y < 0 || estimatedPoint.x > src.cols - 1 || estimatedPoint.y > src.rows - 1) {
				continue;
			}
			else {
                uchar delta;
                if (src.channels() == 1) {
                    delta = abs(src.at<uchar>(center) - src.at<uchar>(estimatedPoint));
                } 
				
				else {
                    Vec3b centerPixel = src.at<Vec3b>(center);
                    Vec3b estimatedPixel = src.at<Vec3b>(estimatedPoint);
                    delta = 0;

                    for (int i = 0; i < 3; i++) {
                        delta += pow(centerPixel[i] - estimatedPixel[i], 2);
                    }
                }

				// Verifica se il punto stimato soddisfa i criteri per essere aggiunto alla regione in crescita
                if ((out.at<uchar>(estimatedPoint) == 0) && (delta < thresh) && (mask.at<uchar>(estimatedPoint) == 0)) {
                    // Controlla se il pixel stimato non è già incluso nella regione
                    // out.at<uchar>(estimatedPoint) == 0

                    // Controlla se la differenza tra il pixel stimato e il pixel del centro della regione è inferiore alla soglia
                    // delta < thresh

                    // Controlla se il pixel stimato non è già stato visitato
                    // mask.at<uchar>(estimatedPoint) == 0

                    // Se tutte le condizioni sono soddisfatte, il pixel stimato viene considerato idoneo per essere aggiunto alla regione in crescita
                    mask.at<uchar>(estimatedPoint) = 1; // Segna il pixel come visitato nella maschera
                    pointStack.push(estimatedPoint);    // Aggiunge il pixel stimato allo stack dei punti da visitare
                }
			}
		}
	}

	return mask;
}

void regionGrowing(Mat src, double minRegionFactor, int maxRegionNumber, int thresh) {
    uchar labels = 1;												 	// Etichetta per identificare le regioni crescenti. Inizia da 1.
    int minRegionArea = int(minRegionFactor * src.rows * src.cols); 	// Calcola l'area minima di una regione in base al fattore dato.

    Mat mask = Mat::zeros(src.rows, src.cols, CV_8U);					 // Maschera binaria per tenere traccia dei pixel visitati (inizialmente tutta a 0).
    Mat out = Mat::zeros(src.rows, src.cols, CV_8U); 					// Immagine di output per memorizzare le regioni segmentate (inizialmente vuota).

    // Scansiona ogni pixel dell'immagine.
    for (int x = 0; x < src.cols; x++) {
        for (int y = 0; y < src.rows; y++) {
            // Controlla se il pixel corrente appartiene già a una regione.
            if (out.at<uchar>(Point(x, y)) == 0) {
                // Chiamata alla funzione grow per espandere una regione partendo dal pixel corrente (x, y).
                mask = grow(src, out, mask, Point(x, y), thresh);
                int maskArea = (int)sum(mask).val[0]; // Calcola l'area della regione generata dalla maschera.

                // Se l'area della regione è sufficiente:
                if (maskArea > minRegionArea) {
                    out += labels * mask; // Aggiunge la regione trovata all'immagine di output con una nuova etichetta.
                    labels++; // Incrementa l'etichetta per la prossima regione.

                    // Mostra la regione corrente (per debug o visualizzazione).
                    imshow("region", mask * 255);
                    waitKey(0);

                    // Se il numero massimo di regioni viene superato, termina con un messaggio di errore.
                    if (labels > maxRegionNumber) {
                        cout << "oversegmentation" << endl;
                        exit(-2);
                    }
                } 
				else {
                    // Se la regione è troppo piccola, la considera come rumore e la aggiunge come fondo.
                    out += mask * 255;
                }
            mask -= mask; // Resetta la maschera per il prossimo utilizzo.
            }
        }
    }
}


int main() {
	Mat img = imread("../images/lenna.jpg", IMREAD_GRAYSCALE);

	if (img.empty()) {
		cout << "Error reading image" << endl;
		exit(-1);
	}

	if (img.rows > 500 || img.cols > 500) {
		resize(img, img, Size(0, 0), 0.5, 0.5);
	}

	imshow("original", img);
	regionGrowing(img, .01, 4, 2);

	waitKey(0);

	return 0;
}
