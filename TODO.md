## Testing
- [x] Introduce sanity checks to the outputted video files (frames, total run time etc.)
    - the outputted videos are slightly longer (5 seconds), I think it's because of the ffmpeg frame seeking behavior
- [ ] Calculate std. div. of each cluster for the TBAccel
- [ ] Get a perf report on the execution (particularly, RAM usage)
- [ ] Test against matlab
- [ ] Elaborate in read me the project set up (actually document)
## Improvements
- [ ] Move to high performance columnar data file format (arrow + parquet)
- [x] Add parallelization to the S matrix computation
    - [ ] Sinkhorn approximation of the S Matrix
## New Stuff
- [ ] xgdboost tree using the the disease progression as label to classify macro time series
- [ ] Using Hidden Markov Model to detect deviation from normal dynamics
    - Some other forecasting (LSTMs, Neural ODEs etc) trained on healthy mice could achieve the same thing
- [ ] KS testing to statistically differentiate between 3D and 2D cases
- [ ] A more dynamic system-ish approach, finding attractors as opposed to examplars
    - Fischer, you can fill this out, getting something on paper would get this moving, a good place to start is a diffusion map to see if we're even in a relatively sane place.