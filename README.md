#  Vehicle Counting with YOLOv8 + SORT

This project counts vehicles in a video using **YOLOv8** for detection and **SORT** for tracking.
It draws boxes around vehicles, assigns IDs, and counts how many cross a line.

---

##  What it does

* Detects cars, motorbikes, buses, and trucks.
* Tracks each vehicle with a unique ID.
* Counts vehicles crossing a red line.
* Saves the processed video with results.

---

##  Setup

1. Clone the repo:

```bash
git clone https://github.com/matinabedi/vehicle-counting.git
cd vehicle-counting
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```



3. Put your input video in the `video/` folder (e.g., `video/input.mp4`).


---

##  Run

```bash
python main.py
```

* Input: `video/input.mp4`
* Output: `video/output.mp4`

