"""One actual broadcast carries all currently held coarse facts/source planes.

The official Communicator has no byte quota. Prior 32KiB/tile quotas belong to
our protocol. This version uses immutable compressed 8px snapshots, original
source clocks/versions, normal semantic merge and actual framework delivery.
No high-resolution submission raster or simulator geometry is transmitted.
"""
from collections import Counter, deque
import hashlib
import json
import pickle
import zlib
import numpy as np
from swarm_rescue.solutions.components.four_state_mapping import ENCODING


def unpack_exact(blob, size):
    dec=zlib.decompressobj();raw=dec.decompress(blob,size+1)
    if len(raw)!=size or dec.unconsumed_tail or not dec.eof or dec.unused_data:
        raise ValueError('invalid bounded snapshot')
    return raw


def fact_snapshot(grid, cache=None):
    raw=(grid.state.tobytes()+grid.stamp.astype('<i4').tobytes()
         +grid.source.astype('<i2').tobytes()+grid.semantic_stamp.astype('<i4').tobytes())
    if cache is not None and raw==cache.fact_raw:return cache.fact_blob
    blob=zlib.compress(raw,1)
    if cache is not None:cache.fact_raw=raw;cache.fact_blob=blob
    return blob


def source_snapshot(grid, cache=None):
    store=grid.origin_support
    if cache is not None and store.revision==cache.source_revision:return cache.source_blobs
    result=[]
    for i in sorted(store.values):
        raw=(store.values[i].tobytes()+store.clocks[i].astype('<i4').tobytes()
             +store.versions[i].astype('<i4').tobytes())
        previous=None if cache is None else cache.source_planes.get(i)
        blob=previous[1] if previous is not None and previous[0]==raw else zlib.compress(raw,1)
        result.append((i,blob))
        if cache is not None:cache.source_planes[i]=(raw,blob)
    result=tuple(result)
    if cache is not None:cache.source_revision=store.revision;cache.source_blobs=result
    return result


def snapshot_token(facts, sources):
    digest=hashlib.blake2s(digest_size=12)
    digest.update(facts)
    for origin,blob in sources:
        if type(origin) is not int or not 0<=origin<2**31:raise ValueError('invalid source token')
        digest.update(origin.to_bytes(4,'little'))
        digest.update(len(blob).to_bytes(4,'little'))
        digest.update(blob)
    return digest.hexdigest()


def merge_full(grid, fact_blob, sources, now, team_size, relay):
    """Validate all planes before accepting; replay creates no new evidence."""
    n=grid.state.size;shape=grid.state.shape
    raw=unpack_exact(fact_blob,11*n)
    values=np.frombuffer(raw[:n],np.uint8)
    stamps=np.frombuffer(raw[n:5*n],'<i4')
    origins=np.frombuffer(raw[5*n:7*n],'<i2')
    semantics=np.frombuffer(raw[7*n:],'<i4')
    known=values!=0
    if (np.any(values>3) or np.any(stamps<0) or np.any(stamps>now)
            or np.any(semantics<0) or np.any(semantics>stamps+1)
            or np.any((values==3)&(semantics==0))
            or np.any(known&((origins<0)|(origins>=team_size)))):
        raise ValueError('invalid fact source/clock/semantic plane')
    if not isinstance(sources,tuple) or len(sources)>team_size:
        raise ValueError('too many source planes')
    parsed=[];ids=set()
    for i,blob in sources:
        if type(i) is not int or not 0<=i<team_size or i in ids:
            raise ValueError('invalid source id')
        ids.add(i);data=unpack_exact(blob,9*n)
        val=np.frombuffer(data[:n],np.uint8).reshape(shape)
        clock=np.frombuffer(data[n:5*n],'<i4').reshape(shape)
        version=np.frombuffer(data[5*n:],'<i4').reshape(shape)
        if (np.any(val>3) or np.any(clock>now) or np.any(clock < -1) or np.any(version<0)
                or np.any((version>0)&((val==0)|(clock<0)))):
            raise ValueError('invalid original source plane')
        parsed.append((i,val,clock,version))
    # The existing authoritative map owns LWW and semantic protection. Incoming
    # copies never enter the local inverse-sensor accumulator as new samples.
    gained=grid._apply(np.flatnonzero(known),values[known],stamps[known],origins[known],
                       now,local=False,semantic=semantics[known])
    fused=0;store=grid.origin_support
    for i,val,clock,version in parsed:
        if i==store.owner:continue
        v,t,k=store.plane(i);use=(version>k)&(val!=0)
        if not use.any():continue
        cells=int(use.sum());fused+=cells
        v[use]=val[use];t[use]=clock[use];k[use]=version[use]
        old_time=store.source_time.get(i,-1);new_time=int(clock[use].max())
        store.source_time[i]=max(old_time,new_time)
        store.max_version[i]=max(store.max_version.get(i,0),int(version[use].max()))
        store.revision+=1;store.counts['effectively_fused_source_cells']+=cells
        if new_time>old_time:
            if i in store.last_delivery:store.intervals.append(now-store.last_delivery[i])
            store.last_delivery[i]=now
        store.events.append(dict(step=now,origin_id=i,origin_observation_step=store.source_time[i],
            origin_version=store.max_version[i],last_relay_id=relay,receive_step=now,cells=cells,
            scope='complete_coarse_snapshot'))
    return int(gained),fused


class FullExchangeWire:
    tag='boundary-full-coarse-v1'

    def __init__(self, base, protocol, owner):
        self.base=base;self.protocol=protocol;self.owner=owner
        self.id=int(owner.identifier);self.n=owner._team_size
        self.sequence=0;self.seen={};self.counts=Counter();self.receipts={};self.processed_tokens={}
        self.events=deque(maxlen=256)
        self.outgoing=('full-exchange-idle',self.id)
        self.fact_raw=None;self.fact_blob=None;self.source_revision=None;self.source_blobs=()
        self.source_planes={}

    def __getattr__(self,name):return getattr(self.base,name)

    def prepare(self, now, *args, **kwargs):
        self.base.prepare(now,*args,**kwargs)
        native=self.base.message()
        g=self.owner.grid
        facts=fact_snapshot(g,self);sources=source_snapshot(g,self)
        meta=zlib.compress(json.dumps(self.protocol.packet(now),separators=(',',':')).encode(),1)
        token=snapshot_token(facts,sources)
        self.sequence+=1
        self.outgoing=(self.tag,self.id,self.sequence,int(now),(g.rows,g.cols,g.p.resolution,ENCODING),
                       facts,sources,meta,native,token)
        size=len(pickle.dumps(self.outgoing,protocol=5))
        self.counts['prepared']+=1;self.counts['prepared_bytes']+=size
        self.counts['maximum_packet_bytes']=max(size,self.counts['maximum_packet_bytes'])
        self.counts['larger_than_old_32k']+=size>32768

    def message(self):
        # Collection happens before every control. Prepare a fresh snapshot
        # from already-held data even if the previous periodic send missed a
        # one-step encounter. No current-step incoming data can enter it.
        d=self.owner;state=d.last_state
        if state is None or d.removed:return ('full-exchange-idle',self.id)
        self.prepare(int(d.elapsed_timestep),state[:2],d.carried_bombs_count(),
                     velocity=state[2:4],wall=None,mode='full-coarse-exchange',force=True)
        return self.outgoing

    def receive(self, messages, now):
        g=self.owner.grid;expected=(g.rows,g.cols,g.p.resolution,ENCODING)
        for sender,packet in messages:
            if not (isinstance(packet,tuple) and len(packet)==10 and packet[0]==self.tag):
                self.base.receive(((sender,packet),),now);continue
            _,origin,sequence,created,shape,facts,sources,meta,native,token=packet
            if (type(origin) is not int or origin==self.id or not 0<=origin<self.n
                    or type(sequence) is not int or sequence<=self.seen.get(origin,-1)
                    or type(created) is not int or not 0<=created<=now or shape!=expected):
                self.counts['duplicate_or_invalid']+=1;continue
            if not (isinstance(native,tuple) and len(native)==10 and native[0]=='team-v2' and native[1]==origin):
                self.counts['invalid_native']+=1;continue
            before=self.base.received_packets
            self.base.receive(((sender,native),),now)
            if before==self.base.received_packets:
                self.counts['native_not_accepted']+=1;continue
            try:
                dec=zlib.decompressobj();raw=dec.decompress(meta,131073)
                if len(raw)>131072 or dec.unconsumed_tail or not dec.eof or dec.unused_data:
                    raise ValueError('invalid report metadata')
                reports=json.loads(raw)
                if snapshot_token(facts,sources)!=token:raise ValueError('snapshot token mismatch')
                if self.processed_tokens.get(origin)==token:
                    # Every byte is still present in the received message.
                    # Monotone source versions and fact clocks cannot lose
                    # data already processed from this exact snapshot.
                    gained=fused=0
                    self.counts['unchanged_full_snapshot_skipped']+=1
                else:
                    gained,fused=merge_full(g,facts,sources,now,self.n,origin)
                    self.processed_tokens[origin]=token
                self.protocol.receive(reports,origin,now)
            except (ValueError,TypeError,KeyError,zlib.error):
                self.counts['snapshot_rejected']+=1;continue
            self.seen[origin]=sequence
            self.receipts[origin]=(created,token,now)
            size=len(pickle.dumps(packet,protocol=5))
            self.counts['received_full_snapshots']+=1;self.counts['received_bytes']+=size
            self.counts['new_known_cells']+=gained;self.counts['source_cells_fused']+=fused
            self.events.append(dict(step=now,origin=origin,source_snapshot_step=created,
                bytes=size,known_gained=gained,source_cells_fused=fused,token=token,
                meaning='entire_received_snapshot_processed_not_global_team_ack'))
