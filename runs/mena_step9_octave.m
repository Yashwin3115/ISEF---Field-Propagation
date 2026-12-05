% Step 9 observed thresholds (Dec 5): runs the authors' Example.m pipeline
% (Mena 2017, data/mena_code, unmodified) under Octave and writes the 50%
% activation amplitude per cell.
%   octave-cli runs/mena_step9_octave.m
% Threshold: the activation probability per amplitude is the fraction of
% trials with a spike (spikes > 1, NaN trials ignored), as in Example.m's
% plots; the 50% amplitude is linearly interpolated between the first
% amplitude reaching >= 0.5 and the one before it; Inf if never reached.
root = fileparts(fileparts(mfilename('fullpath')));
code = fullfile(root, 'data', 'mena_code');
dat = fullfile(root, 'data', 'mena_data');
addpath(fullfile(code, 'Core')); addpath(fullfile(code, 'Display')); addpath(fullfile(code, 'Utils'));
addpath(fullfile(root, 'runs', 'octave_shims'));     % added last = searched first
% Run with OCTAVE_HOME set to the Octave install (the conda-forge build mis-reports its prefix):
%   OCTAVE_HOME=$HOME/octave-env ~/octave-env/bin/octave-cli -W runs/mena_step9_octave.m
cd(code);
arrayObj = Array(512);
params = InitializeArrayRobust(arrayObj, fullfile(dat, 'Art0.mat'));
params.global.tarray = [0 [7:33]];          % as in Example.m
DataStr = fullfile(dat, 'Data.mat');
load(DataStr);
[Output, params] = DoSpikeSortingLargeScale(params, arrayObj, DataStr, 'useNaiveExtrapolate', 0);
out = fullfile(root, 'results', 'mena_comparison', 'mena-prediction-v1');
fid = fopen(fullfile(out, 'observed_thresholds.csv'), 'w');
fprintf(fid, 'cell_index_1based,threshold\n');
fc = fopen(fullfile(out, 'activation_curves.csv'), 'w');
fprintf(fc, 'cell_index_1based,amplitude,p_spike,n_trials\n');
amps = listAmps(:);
for i = 1:numel(Output.neuronInfo.spikes)
  S = Output.neuronInfo.spikes{i};             % J x max(nTrials)
  p = zeros(numel(amps), 1);
  for j = 1:numel(amps)
    s = S(j, :); s = s(~isnan(s));
    p(j) = mean(s > 1);
    fprintf(fc, '%d,%.6g,%.6g,%d\n', i, amps(j), p(j), numel(s));
  end
  k = find(p >= 0.5, 1);
  if isempty(k)
    thr = Inf;
  elseif k == 1
    thr = amps(1);
  else
    thr = amps(k-1) + (0.5 - p(k-1)) / (p(k) - p(k-1)) * (amps(k) - amps(k-1));
  end
  fprintf(fid, '%d,%s\n', i, num2str(thr, 8));
end
fclose(fid); fclose(fc);
disp('done');
