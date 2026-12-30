# import modules
import numpy as np
import matplotlib.pyplot as plt
# length of time series
N = 5000
# dynamic cross correlation
rho = 0.4*np.cos(np.arange(N)/400)
# arrays of independent Gaussian time series
x1 = np.random.randn(N)
x2 = np.random.randn(N)
# construct correlated time series
x3 = rho*x1 + np.sqrt(1 - rho*rho)*x2
# window width
w = 300
# quasi-derivative
IL = np.zeros(N)
IR = np.zeros(N)
dI = np.zeros(N)
for i in range(w,N-w):
	IL[i] = np.corrcoef(x3[i-w:i], x1[i-w:i])[0,1]
	IR[i] = np.corrcoef(x3[i:i+w], x1[i:i+w])[0,1]
	dI[i] = IR[i] - IL[i]
# re-integrate quasi-derivative
Icorr = np.cumsum(dI)/w
Icorr = Icorr - np.mean(Icorr)
# plot x1, x2, and x3
fig, axs = plt.subplots(3,1)
axs[0].plot(x1)
axs[0].set_xlim(0, 5000)
axs[0].set_ylim(-5, 5)
axs[0].set_ylabel(r'$x_1(t)$')
axs[0].set_title('(e)')
axs[1].plot(x2)
axs[1].set_xlim(0, 5000)
axs[1].set_ylim(-5, 5)
axs[1].set_ylabel(r'$x_2(t)$')
axs[2].plot(x3)
axs[2].set_xlim(0, 5000)
axs[2].set_ylim(-5, 5)
axs[2].set_xlabel(r'$t$')
axs[2].set_ylabel(r'$x_3(t)$')
plt.savefig('plotx1x2x3.pdf', bbox_inches='tight')
plt.show()
# plot Icorr
plt.plot(rho, 'r')
plt.plot(Icorr, 'b')
plt.xlabel(r'$t$')
plt.ylabel(r'$C_{3,1}(t)$')
plt.title('(f)')
plt.savefig('QDtestdyncrosscorr.pdf', bbox_inches='tight')
plt.show()
