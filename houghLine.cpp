#include <stdio.h>
#include <opencv2/opencv.hpp>

using namespace cv;
using namespace std;

Mat checkVotesAndDrawLine(Mat src, Mat votes, int distance, int voteThresholding) {
	Mat out = src.clone();

	for (int i = 0; i < votes.rows; i++) {
		for (int j = 0; j < votes.cols; j++) {
			if (votes.at<uchar>(i, j) > voteThresholding) {
				double theta = (j - 90) * CV_PI / 180;
				double cos_t = cos(theta);
				double sin_t = sin(theta);
				int x = (i - distance) * cos_t;
				int y = (i - distance) * sin_t;

				Point pt1(cvRound(x + distance * (-sin_t)), cvRound(y + distance * cos_t));
				Point pt2(cvRound(x - distance * (-sin_t)), cvRound(y - distance * cos_t));

				line(out, pt1, pt2, Scalar(127), 2);
			}
		}
	}

	return out;
}

Mat houghLines(Mat src, int lowThresholding, int highThresholding, int voteThresholding) {
	int distance = hypot(src.rows, src.cols);
	Mat votes = Mat::zeros(distance * 2, 180, CV_8U);

	Mat gauss, edges;
	GaussianBlur(src, gauss, Size(5, 5), 0, 0);
	Canny(gauss, edges, lowThresholding, highThresholding);

	double rho, theta;

	for (int x = 0; x < edges.rows; x++) {
		for (int y = 0; y < edges.cols; y++) {
			if (edges.at<uchar>(x, y) == 255) {
				for (theta = 0; theta < 180; theta++) {
					rho = distance + (y * cos((theta - 90) * CV_PI / 180)) + (x * sin((theta - 90) * CV_PI / 180));
					votes.at<uchar>(rho, theta)++;
				}
			}
		}
	}

	return checkVotesAndDrawLine(src, votes, distance, voteThresholding);
}

int main() {

	Mat imgForHoughLines = imread("../images/jetplane.tif", IMREAD_GRAYSCALE);

	if (imgForHoughLines.empty()) {
		cout << "Error reading image" << endl;
		exit(-1);
	}
	
	Mat houghLinesImg = houghLines(imgForHoughLines, 90, 160, 100);

	imshow("original", imgForHoughLines);
	imshow("hough lines", houghLinesImg);

	waitKey(0);

	return 0;
}