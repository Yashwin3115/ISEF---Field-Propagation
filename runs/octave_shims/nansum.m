function s = nansum(x, dim)
% Octave shim (statistics-package function used by the Mena 2017 code).
x(isnan(x)) = 0;
if nargin < 2, s = sum(x); else, s = sum(x, dim); end
end
