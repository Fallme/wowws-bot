"""Rebuild simulator coastlines from the installed client's transparent minimap land layers."""
import argparse
import json
import struct
import zlib
from pathlib import Path
import cv2
import numpy as np

def read_land(game, index, arena):
    blob = index.read_bytes()
    nodes, files, volumes = struct.unpack_from('<III', blob, 16)
    tree, entries, packages = [16+n for n in struct.unpack_from('<QQQ', blob, 32)]
    paths = {}
    for pos in range(tree, tree+32*nodes, 32):
        length, offset, key, parent = struct.unpack_from('<QQQQ', blob, pos)
        paths[key] = (blob[pos+offset:pos+offset+length].rstrip(b'\0').decode(), parent)
    keys = {k for k,(name,parent) in paths.items() if name=='minimap.png' and paths.get(parent,('',))[0].lower()==arena.lower()}
    if not keys: return None
    packs = {}
    for pos in range(packages, packages+24*volumes, 24):
        length, offset, key = struct.unpack_from('<QQQ',blob,pos)
        packs[key] = blob[pos+offset:pos+offset+length].rstrip(b'\0').decode()
    for pos in range(entries,entries+48*files,48):
        key,pack,offset,codec,_,size,crc,raw_size=struct.unpack_from('<QQQIIIIQ',blob,pos)
        if key not in keys: continue
        with (game/'res_packages'/packs[pack]).open('rb') as stream:
            stream.seek(offset); raw=stream.read(size)
        if size!=raw_size: raw=zlib.decompress(raw,-15)
        if len(raw)!=raw_size or zlib.crc32(raw)!=crc: raise ValueError('land texture integrity')
        return cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('game',type=Path);args=ap.parse_args()
    catalog=Path(__file__).resolve().parents[1]/'frontend/helm_maps.js'
    maps=json.loads(catalog.read_text(encoding='utf-8-sig').split(' = ',1)[1].strip().rstrip(';'))
    build=max((p for p in (args.game/'bin').iterdir() if p.name.isdigit() and (p/'idx').exists()),key=lambda p:int(p.name))
    for m in maps.values():
        for index in (build/'idx').glob('spaces*.idx'):
            im=read_land(args.game,index,m['name'])
            if im is None: continue
            if im.ndim!=3 or im.shape[2]!=4: raise ValueError(m['name'])
            mask=np.uint8(im[:,:,3]>=128)*255
            contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            polygons=[]
            for contour in contours:
                if abs(cv2.contourArea(contour))<4:continue
                pts=cv2.approxPolyDP(contour,.85,True)[:,0]
                if len(pts)>=3: polygons.append(np.round(pts/[im.shape[1],im.shape[0]],5).tolist())
            m.update(islands=polygons,source='client_minimap',build=build.name)
            print(m['name'],len(polygons),round(mask.mean()/255,3));break
        else: raise ValueError('Missing land: '+m['name'])
    catalog.write_text('const helmMaps = '+json.dumps(maps,separators=(',',':'))+';\n',encoding='utf8')
if __name__=='__main__': main()
