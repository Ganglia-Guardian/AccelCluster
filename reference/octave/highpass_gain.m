% Frequency response of processData.m filters. Run: octave-cli highpass_gain.m (needs butter_highpass_manual.m on path)
pkg load signal
fs = 200; t = (0:fs*60-1)/fs;
[b,a] = butter(1, 0.5/(fs/2), "high");
printf("toolbox butter: b=[%g %g] a=[%g %g]\n", b, a);
printf("%8s %14s %14s %14s\n", "f(Hz)", "manual", "filter(b,a)", "filtfilt(b,a)");
for f = [0.05 0.2 0.5 2 10 50 90 99]
  x = sin(2*pi*f*t)(:);
  g = @(y) sqrt(mean(y(end/2:end).^2)) / sqrt(mean(x(end/2:end).^2));
  printf("%8.2f %14.4f %14.4f %14.4f\n", f, g(butter_highpass_manual(x,0.5,fs)), g(filter(b,a,x)), g(filtfilt(b,a,x)));
end
