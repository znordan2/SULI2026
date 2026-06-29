import numpy as np
from d3d_db import db_query
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from d3ddata import d3dsignal


query = ("SELECT shot, time_of_shot, pulse_length, ip, btor, a, r, kappa "
         "FROM summaries "
         "WHERE shot >=190000 AND pulse_length >=4")
df = db_query(query)
print(df)

sns.pairplot(df, vars = ['a', 'r', 'kappa'])
plt.savefig('geometry_pairplot.png')
plt.show()
