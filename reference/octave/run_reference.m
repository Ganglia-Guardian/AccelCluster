% Run the original MATLAB clustering chain under GNU Octave on one cleaned motion matrix.
%   octave-cli run_reference.m <repo_root> <motion.csv> <out_dir> <variant>
% motion.csv: MATLAB DataOutput layout, columns = reg, ts, acc xyz, gyr xyz, mag xyz, counter.
% variant: "current" = processData.m in the repo (manual filters, 2026-03-28),
%          "orig2025" = processData_orig2025.m (toolbox butter+filtfilt, medfilt1; git 7be6f21).
args = argv();
repo = args{1}; csvfile = args{2}; outdir = args{3}; variant = args{4};
pkg load signal
cu = fullfile(repo, 'Matlab code', 'Utilities', 'Offline', 'Clustering Utilities');
addpath(fullfile(repo, 'Matlab code', 'Utilities', 'Offline'));
addpath(cu);
addpath(fullfile(repo, 'reference', 'octave'));
mkdir(outdir); cd(outdir);
M = dlmread(csvfile, ',');
DataOutput = {M};
Sensor.Vars.fs = 200; Sensor.Vars.accRg = 4; Sensor.Vars.gyrRg = 1000;
tic;
if strcmp(variant, 'orig2025')
  processData_orig2025(DataOutput, Sensor, 1);
else
  processData(DataOutput, Sensor, 1);
end
t_process = toc;
load('./AccProcessedData/DataOutput_1_processed.mat');
data = Sensor;
S = load(fullfile(cu, 'hardHistNew.mat')); hardHist = S.hardHistNew;
tic;
[StructData, vars] = findFeaturesWireless3DArena(data, 'generic');
[StructData, vars] = findFeaturesWireless3DArena(data, 'hardcoded', hardHist, StructData);
[newWin, windowMatrix] = runBuildMatrix(StructData, 2, 60, 20);
t_features = toc;
threshNR = StructData.histCutOff.threshNr;
tic; [Dsim, s] = runDistanceSim(newWin, threshNR, 2, 100); t_sim = toc;
param = min(s(:,3));
tic; [idxAP, netsim, dpsim, expref] = apclusterSparse(s, param); t_ap = toc;
apClusters = runClusterRelabeling(idxAP, size(Dsim,1), 1:size(Dsim,1));
func = [StructData.func{1}, StructData.func{2}, StructData.func{3}, StructData.func{4}];
thresh4 = StructData.histCutOff.thresh{4};
timing = [t_process, t_features, t_sim, t_ap];
save('-v7', 'reference.mat', 'func', 'newWin', 'Dsim', 'param', 'idxAP', 'apClusters', 'netsim', ...
     'thresh4', 'timing', 'threshNR');
printf('variant=%s windows=%d clusters=%d timing process=%.2f features=%.2f sim=%.2f ap=%.2f\n', ...
       variant, size(newWin,1), numel(unique(idxAP)), timing);
