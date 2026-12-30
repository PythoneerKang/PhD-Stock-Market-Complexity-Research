# import modules
import os
import numpy as np
import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as patches
_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Data", "original_codes",
)
# import data
t = np.load(os.path.join(_DATA_DIR, 'GOOGt.npy'), allow_pickle=True)
r1 = np.load(os.path.join(_DATA_DIR, 'GOOGr.npy'))
r2 = np.load(os.path.join(_DATA_DIR, 'MSFTr.npy'))
# get length of return array
N = len(r1)
# window sizes
w = np.arange(20, 250, 10)
# initialize heat map of quasi-derivative
dImap = []
# iterate through window sizes
for k in range(len(w)):
	# quasi-derivative of mean
	IL = np.zeros(N)
	IR = np.zeros(N)
	dI = np.zeros(N)
	for i in range(w[k],N-w[k]):
		IL[i] = np.corrcoef(r1[i-w[k]:i],r2[i-w[k]:i])[0,1]
		IR[i] = np.corrcoef(r1[i:i+w[k]],r2[i:i+w[k]])[0,1]
		dI[i] = IR[i] - IL[i]
	dImap.append(dI)
# range of colors
dImerge = []
for k in range(len(w)):
	dImerge = dImerge + dImap[k].tolist()
sigmadI = np.std(dImerge)
gradient = np.linspace(-sigmadI, sigmadI, 256)
norm = mpl.colors.Normalize(vmin=min(gradient), vmax=max(gradient))
# initialize heatmap of dImap
fig, ax1 = plt.subplots()
# create filled patches for each dI array
for k in range(len(w)):
	# loop over each dI array
	for i in range(N):
		# create rectangular patch
		rect = patches.Rectangle((i, k), 1, 1, facecolor=cm.ScalarMappable(norm=norm, cmap=cm.jet).to_rgba(dImap[k][i]))
		ax1.add_patch(rect)
ax1.set_xticks([754, 1763, 2769, 3775, 4782])
ax1.set_xticklabels(['2008', '2012', '2016', '2020', '2024'])
ax1.set_xlabel('year')
ax1.set_yticks([0, 4, 9, 14, 19, 24])
ax1.set_yticklabels(['20', '50', '100', '150', '200', '250'])
ax1.set_ylabel(r'$w$')
plt.title('(c)')
plt.axis([0, N+1, 0, len(w)])
plt.savefig('QDGOOGMSFTxcorrheatmap.pdf', bbox_inches='tight')
plt.show()
# integral quasi-derivative for w = 150
IQD = np.cumsum(dImap[14])/150
# mean of IQD
IQDbar = np.mean(IQD)
# mean of overall cross correlations
cGOOGMSFT = np.corrcoef(r1, r2)[0,1]
# shift IQD
IQD = IQD - IQDbar + cGOOGMSFT
# plot IQD for w = 150
plt.plot(t, IQD)
plt.axis([datetime.datetime(2005,1,1), datetime.datetime(2024,1,1), 0, 1])
plt.xlabel('year')
plt.ylabel(r'$C_{\rm{GOOG}, \rm{MSFT}}(t)$')
plt.title('(d)')
plt.savefig('IQDGOOGMSFTw150.pdf', bbox_inches='tight')
plt.show()
