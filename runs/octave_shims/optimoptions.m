function o = optimoptions(solver, varargin)
% Octave shim for MATLAB's optimoptions (used by the Mena 2017 code only as
% optimoptions('fminunc','Algorithm','trust-region','GradObj','on')).
% Octave's fminunc takes optimset options; 'Algorithm' has no Octave
% equivalent and is dropped (Octave uses its own trust-region dogleg).
args = {};
for k = 1:2:numel(varargin)
  if ~strcmpi(varargin{k}, 'Algorithm')
    args(end+1:end+2) = varargin(k:k+1);
  end
end
o = optimset(args{:});
end
