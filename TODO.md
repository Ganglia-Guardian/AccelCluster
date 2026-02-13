## Testing
- [x] Introduce sanity checks to the outputted video files (frames, total run time etc.)
    - the outputted videos are slightly longer (5 seconds), I think it's because of the ffmpeg frame seeking behavior
- [ ] Calculate std. div. of each cluster for the TBAccel
- [ ] Get a perf report on the execution (particularly, RAM usage)
- [ ] Test against matlab
- [ ] Elaborate in read me the project set up (actually document)
## Improvement
- [ ] Move to high performance columnar data file format (arrow + parquet)
- [ ] Add parallelization to the S matrix computation