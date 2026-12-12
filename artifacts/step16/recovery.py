"""Offline vector plot, from the independently replayed per-round records."""

def draw(data, output):
    palette = [
        ('ClusFLOT-Unified','Unified','#116AA2',''),
        ('ClusFLOT-DenseOT-ClusterMean','DenseOT-ClusterMean','#A94A26','6 4'),
        ('ClusFLOT-Legacy','Legacy','#7953A1','10 4 2 4'),
        ('Clustered-Prefix','Clustered-Prefix','#007664',''),
    ]
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="486" viewBox="0 0 1000 486" role="img" aria-labelledby="title desc">',
             '<title id="title">UCI-HAR · Post-training accuracy of the nine shifted clients</title>',
             '<desc id="desc">The label regime changes in round 21. Each line tracks the same nine participants across forty rounds, with equal weight per client.</desc>',
             '<rect width="1000" height="486" fill="white"/>',
             '<g font-family="Arial, Helvetica, sans-serif" font-size="14" fill="#1C3348">']
    def text(x,y,s,color='#1C3348',align='start',size=14,bold=400):
        lines.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{bold}" fill="{color}">{s}</text>')
    def x(t):
        return 69+(t-1)*17
    def y(a):
        return 421-a*320
    text(25,33,'UCI-HAR    /    Post-training accuracy of the nine shifted clients',size=22,bold=700)
    text(25,58,'Temporal split    •    Seed 42    •    Equal weight per client    •    Local train and test labels change together in R21',color='#536577')
    lines.append(f'<rect x="{x(20.5)}" y="101" width="{x(40)-x(20.5)}" height="320" fill="#F1F5F9"/>')
    for v in range(0,101,20):
        h=y(v/100)
        lines.append(f'<line x1="69" y1="{h}" x2="732" y2="{h}" stroke="#D7E0E9"/>')
        text(57,h+5,str(v)+'%',align='end',color='#536577')
    text(x(20.5)+9,91,'R21 label shift',size=13,bold=700)
    lines.append(f'<path stroke="#5B6F81" stroke-dasharray="4 4" d="M{x(20.5)} 101V421"/>')
    for t in [1,5,10,15,20,25,30,35,40]:
        text(x(t),445,str(t),align='middle',color='#536577')
    text(400,471,'Round',align='middle',bold=700)
    series=[]
    for name,alias,color,dash in palette:
        values=[m['shift_group_accuracy'] for m in data if m['arm']==name]
        coords=' '.join(f'{x(i)},{y(a):.2f}' for i,a in enumerate(values,1))
        lines.append(f'<polyline fill="none" points="{coords}" stroke="{color}" stroke-width="2.7" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
        for i,a in enumerate(values,1):
            lines.append(f'<circle cx="{x(i)}" cy="{y(a):.2f}" r="{3.4 if i in [20,21,40] else 1.7}" fill="{color}"><title>{alias} · R{i} · {a:.2%}</title></circle>')
        series.append((y(values[-1]),alias,color,values[-1]))
    last=95
    for h,alias,color,a in sorted(series):
        pos=max(h,last+26)
        lines.append(f'<path d="M738 {h} L752 {pos}" fill="none" stroke="{color}"/>')
        text(759,pos+5,alias,color,size=14,bold=700)
        text(981,pos+5,f'{a:.2%}',color,align='end',bold=700)
        last=pos
    lines.append('</g></svg>')
    output.write_bytes(('\n'.join(lines)+'\n').encode())
