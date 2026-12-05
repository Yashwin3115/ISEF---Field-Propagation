function varargout = nanmin(varargin)
% Octave shim: min already ignores NaN in Octave.
[varargout{1:max(nargout,1)}] = min(varargin{:});
end
