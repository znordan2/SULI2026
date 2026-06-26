# grab_zeff_data.py
#
# Program grabs Zeff data from the tree

import MDSplus



tagname = connection.get('findsig("' + tag + '",_treename)').value
treename = connection.get("_treename").value
connection.openTree(treename, numshot)
signal.z = connection.get("_sig = " + tagname).data()
signal.zunit = connection.get("units_of(_sig)").data()
signal.ndim = numpy.ndim(signal.z)
signal.x = connection.get("dim_of(_sig)").data()
signal.xunit = connection.get("units_of(dim_of(_sig))").data()
if signal.xunit == "" or signal.xunit == " ":
signal.xunit = connection.get("units(dim_of(_sig))").data()
if signal.ndim > 1:
signal.y = connection.get("dim_of(_sig,1)").data()
signal.yunit = connection.get("units_of(dim_of(_sig,1))").data()

