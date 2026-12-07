#include <opencv2/opencv.hpp>
using namespace cv;
using namespace std;

// ================= SPLIT & MERGE =================
// 3 passi:   1) SPLIT   2) MERGE   3) COLORA
//
// Quadranti, si leggono come un libro:   0 1
//                                        2 3
//   colonna = i % 2      riga = i / 2
//
// Lati in senso orario: SOPRA {0,1}  DESTRA {1,3}  SOTTO {2,3}  SINISTRA {0,2}
// Il lato opposto di LATO[l] e' LATO[l+2]
// =================================================

const double TH = 8;  // soglia: omogeneo se dev. standard <= TH
const int MIN = 6;    // non dividere sotto questa larghezza

const int LATO[4][2] = {{0, 1}, {1, 3}, {2, 3}, {0, 2}};

struct Nodo {
    Rect r;                // area del nodo
    Scalar media;
    double sd;             // dev. standard (max sui canali)
    Nodo* figlio[4] = {};  // tutti nullptr = foglia
    vector<Nodo*> unite;   // regioni fuse in un unico gruppo
    bool preso[4] = {};    // figlio[i] e' gia' nel gruppo?
};

bool omogeneo(Nodo* n) { return n->sd <= TH; }

// 1) SPLIT: non omogeneo e abbastanza grande -> dividi in 4
Nodo* split(const Mat& img, Rect r) {
    Nodo* n = new Nodo{r};
    Scalar sd;
    meanStdDev(img(r), n->media, sd);
    n->sd = max({sd[0], sd[1], sd[2]});
    if (!omogeneo(n) && r.width > MIN) {
        int w = r.width / 2, h = r.height / 2;
        for (int i = 0; i < 4; i++)
            n->figlio[i] = split(img, Rect(r.x + i % 2 * w, r.y + i / 2 * h, w, h));
    }
    return n;
}

void unisci(Nodo* n, int i) {
    n->unite.push_back(n->figlio[i]);
    n->preso[i] = true;
}

// 2) MERGE: cerca un lato omogeneo, poi prova il lato opposto
void merge(Nodo* n) {
    if (!n->figlio[0]) { n->unite = {n}; return; }  // foglia: gruppo di se stessa

    Nodo** f = n->figlio;
    for (int l = 0; l < 4; l++) {
        auto [a, b] = LATO[l];
        auto [c, d] = LATO[(l + 2) % 4];  // lato opposto
        if (omogeneo(f[a]) && omogeneo(f[b])) {
            unisci(n, a); unisci(n, b);
            if (omogeneo(f[c]) && omogeneo(f[d])) { unisci(n, c); unisci(n, d); }
            else { merge(f[c]); merge(f[d]); }
            return;
        }
    }
    for (int i = 0; i < 4; i++) merge(f[i]);  // nessun lato omogeneo: scendi
}

// 3) COLORA: il gruppo prende la media delle sue regioni, poi scendi nei figli non presi
void colora(Mat& out, Nodo* n) {
    if (!n->unite.empty()) {
        Scalar m;
        for (Nodo* u : n->unite) m += u->media;
        m /= (double)n->unite.size();
        for (Nodo* u : n->unite) out(u->r).setTo(m);
    }
    for (int i = 0; i < 4; i++)
        if (n->figlio[i] && !n->preso[i]) colora(out, n->figlio[i]);
}

int main() {
    Mat img = imread("lenna.jpg");
    if (img.empty()) return cerr << "Errore lettura immagine\n", -1;

    int d = 1 << (int)log2(min(img.cols, img.rows));  // quadrato con lato potenza di 2
    Mat s;
    GaussianBlur(img(Rect(0, 0, d, d)).clone(), s, Size(5, 5), 0);  // clone: il blur non vede fuori dal quadrato

    Nodo* root = split(s, Rect(0, 0, d, d));  // 1
    merge(root);                              // 2
    Mat out = s.clone();
    colora(out, root);                        // 3

    imshow("originale", img);
    imshow("split and merge", out);
    waitKey();
}
