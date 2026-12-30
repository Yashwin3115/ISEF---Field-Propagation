% Runs the authors' algorithm (data/mena_code, unmodified, with runs/octave_shims).
%   octave-cli -W authors.m DATA.mat OUT.mat        (OUT.mat goes in results/runs/spike_recovery_bench)
a=argv(); here=fileparts(mfilename('fullpath')); root=fileparts(fileparts(here));
md=getenv('MENA_DIR'); if isempty(md), md=fullfile(root,'data','mena_data'); end
W=fullfile(root,'results','runs','spike_recovery_bench'); C=fullfile(root,'data','mena_code');
addpath(fullfile(C,'Core'));addpath(fullfile(C,'Utils'));addpath(fullfile(C,'Display'));addpath(fullfile(root,'runs','octave_shims'));
cd(C); arrayObj=Array(512); PF=fullfile(W,'params.mat');
if exist(PF,'file'), load(PF); else
params=InitializeArrayRobust(arrayObj,fullfile(md,'Art0.mat')); save('-v7',PF,'params'); P=arrayObj.getPositions; save('-v7',fullfile(W,'pos.mat'),'P'); end
params.global.tarray=[0 [7:33]];
[Output,params]=DoSpikeSortingLargeScale(params,arrayObj,a{1},'useNaiveExtrapolate',0);
J=size(Output.neuronInfo.spikes{1},1); S=zeros(24,J,51); for n=1:24, S(n,:,:)=Output.neuronInfo.spikes{n}; end
save('-v7',fullfile(W,a{2}),'S');
