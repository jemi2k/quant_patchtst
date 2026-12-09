'use strict';
/* Epoch milliseconds and durable DIB indices come from Python. The chart only draws. */
const L = LightweightCharts, $ = id => document.getElementById(id);
const utc = ms => new Date(ms).toISOString().replace('T', ' ').replace('Z', ' UTC');
const maxBars = 4000;
let bridge, chart, series, plugin, axis, style, seconds, epoch, ordered = [];
let byKey = new Map(), decisions = new Map(), glyphs = new Map();
let historyBusy = false, noOlder = false, detached = false, drawing = false, latestSeen = -1;
let lastOlderKey = null;
let setups = {}, redrawSetups, completedIndex = -1;
const percent = value => value == null ? undefined : (100*value).toFixed(1)+'%';

function entrySlot(pair) {
    if (!ordered.length) return null;
    const first = ordered[0], last = ordered.at(-1);
    if (axis === 'time') {
        const key = Math.floor(pair.entry_time / (seconds * 1000)) * seconds;
        if (key < first.time) return -Infinity;
        if (!byKey.has(key)) return null;
        return ordered.findIndex(b=>b.time===key) + (pair.entry_time/1000-key)/seconds;
    }
    if (pair.entry_id < first.first_agg_id) return -Infinity;
    if (pair.entry_id > last.last_agg_id)
        return last.time===completedIndex ? ordered.length : null;
    let lo=0, hi=ordered.length-1;
    while(lo<hi) {
        const mid=Math.floor((lo+hi)/2);
        if(ordered[mid].last_agg_id<pair.entry_id) lo=mid+1; else hi=mid;
    }
    return ordered[lo].first_agg_id<=pair.entry_id ? lo : null;
}
function drawLevels(levels) {
    const opening = !Object.keys(setups).length && Object.keys(levels).length;
    setups = levels;
    if(opening && ordered.length && chart.timeScale().scrollPosition()>=-1)
        chart.timeScale().scrollToPosition(15,false);
    if(redrawSetups) redrawSetups();
}
function paintSetups(target) {
    target.useMediaCoordinateSpace(({context:c,mediaSize:{width,height}})=>{
        const pairs=Object.entries(setups);
        if(!pairs.length) return;
        const pair=pairs[0][1], slot=entrySlot(pair);
        if(slot===null) return;
        const x=slot===-Infinity?-1:chart.timeScale().logicalToCoordinate(slot);
        if(x==null || x>width) return;
        const left=Math.max(0,x), entryY=series.priceToCoordinate(pair.entry);
        if(entryY==null) return;
        c.save();
        c.font='11px Segoe UI, sans-serif';
        for(const [head,setup] of pairs){
            for(const key of ['tp','sl']){
                const profit=key==='tp', y=series.priceToCoordinate(setup[key]);
                if(y==null) continue;
                c.fillStyle=profit?'rgba(39,184,123,.18)':'rgba(230,84,91,.18)';
                c.fillRect(left,Math.min(entryY,y),width-left,Math.abs(entryY-y));
                c.strokeStyle=profit?'#58c796':'#ef898a';
                c.setLineDash(profit?[]:[5,3]);
                c.beginPath();c.moveTo(left,y);c.lineTo(width,y);c.stroke();
                const title=head.toUpperCase()+' '+(profit?'TP':'SL')+'  $'+Number(setup[key].toPrecision(10));
                c.fillStyle=c.strokeStyle;
                c.fillText(title,Math.max(4,width-c.measureText(title).width-5),y-3);
            }
        }
        if(x>=0){
            c.strokeStyle='#cedbe7';c.setLineDash([3,4]);
            c.beginPath();c.moveTo(x,0);c.lineTo(x,height);c.stroke();
            c.fillStyle='#e4edf2';c.beginPath();c.arc(x,entryY,3,0,2*Math.PI);c.fill();
            const text='Entry '+utc(pair.entry_time)+'  $'+pair.entry;
            c.fillText(text,Math.max(3,Math.min(x+5,width-c.measureText(text).width-4)),height-9);
        }
        c.restore();
    });
}
function setupPrimitive() {
    const renderer={draw:paintSetups};
    const views=[{renderer:()=>renderer,zOrder:()=>'normal'}];
    return {
        attached:({requestUpdate})=>{redrawSetups=requestUpdate;},
        detached:()=>{redrawSetups=null;},
        paneViews:()=>views,
        autoscaleInfo:(from,to)=>{
            const pairs=Object.values(setups);
            if(!pairs.length) return null;
            const slot=entrySlot(pairs[0]);
            if(slot===null || slot>to+1) return null;
            const prices=pairs.flatMap(p=>[p.entry,p.tp,p.sl]);
            return {priceRange:{minValue:Math.min(...prices),maxValue:Math.max(...prices)}};
        }
    };
}
const colors = { up:'#3bbd9d', down:'#ed797e', line:'#67b5d1' };
function label(t, detailed) {
    const stamp = axis === 'dib' ? byKey.get(t)?.utc : t * 1000;
    if (stamp == null) return '';
    const text = utc(stamp);
    return detailed ? text : text.slice(5,16);
}
function reset(config) {
    epoch = config.epoch; axis = config.axis; style = config.style; seconds = config.seconds;
    ordered=[]; byKey.clear(); decisions.clear(); glyphs.clear();
    noOlder=false; detached=false; historyBusy=false; latestSeen=-1; lastOlderKey=null;
    $('detail').hidden=true; $('latest').hidden=true; $('inspection').textContent='';
    if (chart) chart.remove();
    chart=L.createChart($('chart'),{
        autoSize:true, layout:{background:{type:'solid',color:'#101820'},textColor:'#9eadbb',fontFamily:'Segoe UI, sans-serif',fontSize:11,attributionLogo:true},
        grid:{vertLines:{color:'#1c2731'},horzLines:{color:'#1e2b35'}},
        crosshair:{mode:L.CrosshairMode.Normal},rightPriceScale:{borderColor:'#35434e',scaleMargins:{top:.15,bottom:.15}},
        timeScale:{borderColor:'#35434e',rightOffset:3,barSpacing:8,fixLeftEdge:false,timeVisible:true,
                   tickMarkFormatter:t=>label(t,false),shiftVisibleRangeOnNewBar:true},
        localization:{timeFormatter:t=>label(t,true)}
    });
    const appearance=style==='Candles'? {upColor:colors.up,downColor:colors.down,wickUpColor:colors.up,wickDownColor:colors.down,borderVisible:false} :
        style==='Area'? {lineColor:colors.line,topColor:'#48869f75',bottomColor:'#48869f03',lineWidth:2} :
                        {color:colors.line,lineWidth:2};
    series=chart.addSeries({Candles:L.CandlestickSeries,Line:L.LineSeries,Area:L.AreaSeries}[style],appearance);
    setups=config.levels || {}; completedIndex=-1;
    series.attachPrimitive(setupPrimitive());
    plugin=L.createSeriesMarkers(series,[]);
    chart.subscribeCrosshairMove(e=>{
        const b=byKey.get(e.time);
        $('inspection').textContent=b ? label(e.time,true)+'    O '+b.open+'   H '+b.high+'   L '+b.low+'   C '+b.close : '';
    });
    chart.subscribeClick(e=>{
        const id=e.hoveredInfo?.objectId ?? e.hoveredObjectId;
        if (glyphs.has(id)) showDetails(glyphs.get(id)); else $('detail').hidden=true;
    });
    chart.timeScale().subscribeVisibleLogicalRangeChange(()=>{ if (!drawing) navigate(); });
}
function navigate() {
    if (!ordered.length || !bridge) return;
    const range=chart.timeScale().getVisibleLogicalRange(); if (!range) return;
    $('latest').hidden=!detached && range.to >= ordered.length-2;
    if (historyBusy) return;
    if (range.from<8 && !noOlder && lastOlderKey!==ordered[0].time) {
        historyBusy=true; lastOlderKey=ordered[0].time;
        bridge.page(epoch,'older',ordered[0].time);
    } else if (detached && range.to>ordered.length-8) {
        historyBusy=true; bridge.page(epoch,'newer',ordered[ordered.length-1].time);
    }
}
function point(b) {
    return style==='Candles'?{time:b.time,open:b.open,high:b.high,low:b.low,close:b.close}:{time:b.time,value:b.close};
}
function markerKey(s) {
    const t=axis==='dib'?s.idx:Math.floor(s.decision_time/(seconds*1000))*seconds;
    return byKey.has(t)?t:null; // Never let the marker plugin snap to a neighbouring bar.
}
function markers() {
    glyphs.clear();
    for(const s of decisions.values()){
        const t=markerKey(s); if(t===null) continue;
        for(const head of ['long','short']){
            if(s.scores[head]===undefined) continue;
            const id=head+'-'+t;
            if(!glyphs.has(id)) glyphs.set(id,[]);
            glyphs.get(id).push(s);
        }
    }
    const list=[];
    for(const [id,events] of glyphs){
        const long=id.startsWith('long-');
        list.push({id,time:markerKey(events[0]),position:long?'belowBar':'aboveBar',
            shape:long?'arrowUp':'arrowDown',color:long?colors.up:colors.down,
            text:events.length>1?String(events.length):'',size:.85});
    }
    plugin.setMarkers(list.sort((a,b)=>a.time-b.time));
}
function showDetails(events) {
    const sel=$('decisions'); sel.replaceChildren();
    for(const s of events) sel.add(new Option(utc(s.decision_time)+' · #'+s.idx));
    sel.hidden=events.length===1;
    function render(){
        const s=events[sel.selectedIndex], fields=$('fields'); fields.replaceChildren();
        for(const [k,v] of Object.entries({'Instrument':s.asset,'Decision UTC':utc(s.decision_time),'Model':s.model_id,
                'DIB configuration':s.cfg,'Long model score':percent(s.scores.long),'Short model score':percent(s.scores.short),
                'Input bars':s.first_bar+' – '+s.idx,'First close':utc(s.first_time),'Aggregate IDs':s.first_agg_id+' – '+s.last_agg_id,
                'Generation':s.generation,'Window SHA-256':s.window_sha256,'Source':s.origin})){
            if(v===undefined) continue;
            const dt=document.createElement('dt'),dd=document.createElement('dd');
            dt.textContent=k;dd.textContent=v;fields.append(dt,dd);
        }
    }
    sel.onchange=render; render(); $('detail').hidden=false;
}
function receive(payload) {
    if(payload.epoch!==epoch) return;
    const kind=payload.kind, page=payload.bars;
    if(payload.lastIdx!==undefined) completedIndex=payload.lastIdx;
    const previous=ordered.length, priorFirst=ordered[0]?.time, priorLast=ordered.at(-1)?.time;
    const range=chart.timeScale().getVisibleLogicalRange();
    let rebuild=false, markerChange=false;
    for(const s of payload.signals) {
        if(detached && markerKey(s)===null && !page.length) continue;
        if(!decisions.has(s.record)){decisions.set(s.record,s);markerChange=true;}
    }
    if(kind==='older'||kind==='newer') historyBusy=false;
    if(kind==='older' && !page.length) noOlder=true;
    if(kind==='latest' && page.length) latestSeen=Math.max(latestSeen,page.at(-1).time);
    if(kind==='newer' && (!page.length || page.at(-1).time>=latestSeen)) detached=false;
    drawing=true;
    try {
        for(const b of page){
            if(kind==='latest' && detached) break;
            const old=byKey.get(b.time);
            if(old && ['open','high','low','close','utc'].every(k=>old[k]===b[k])) continue;
            byKey.set(b.time,b);
            if(!old && decisions.size) markerChange=true;
            if(kind!=='latest' || (priorLast!==undefined && b.time<priorLast)) rebuild=true;
            else series.update(point(b));
        }
        if(page.length && (rebuild || byKey.size!==previous)) ordered=Array.from(byKey.values()).sort((a,b)=>a.time-b.time);
        if(page.length && !rebuild && byKey.size===previous && ordered.length && byKey.has(page.at(-1).time)) {
            const tail=ordered.at(-1); if(tail.time===page.at(-1).time) ordered[ordered.length-1]=byKey.get(tail.time);
        }
        if(ordered.length>maxBars){
            const browsingPast=kind==='older' || (kind==='latest' && range && range.to<previous/2);
            ordered=browsingPast?ordered.slice(0,maxBars):ordered.slice(-maxBars);
            byKey=new Map(ordered.map(b=>[b.time,b]));rebuild=true; markerChange=true;
            for(const [id,s] of decisions){
                if(markerKey(s)===null)decisions.delete(id);
            }
            detached=browsingPast; if(!browsingPast){noOlder=false;lastOlderKey=null;}
        }
        if(rebuild){
            series.setData(ordered.map(point));
            if(range && previous){
                const shift=ordered.findIndex(b=>b.time===priorFirst);
                const delta=shift>=0?shift:-Math.max(0,previous-ordered.filter(b=>b.time<=priorLast).length);
                chart.timeScale().setVisibleLogicalRange({from:range.from+delta,to:range.to+delta});
            }
        }
        if(!previous && ordered.length){
            const values=ordered.slice(-80).flatMap(b=>[b.open,b.close]);
            const precision=Math.min(10,Math.max(2,...values.map(p=>{
                const [s,e]=p.toString().split('e');return (s.split('.')[1]?.length||0)-Number(e||0);
            })));
            series.applyOptions({priceFormat:{type:'price',precision,minMove:10**(-precision)}});
            chart.timeScale().setVisibleLogicalRange({from:Math.max(-1,ordered.length-85),to:ordered.length+2});
        }
        if(markerChange) markers();
    } finally {drawing=false;}
    if(kind!=='older' || page.length) requestAnimationFrame(navigate);
}
$('dismiss').onclick=()=>{$('detail').hidden=true;};
$('latest').onclick=()=>{if(detached)bridge.latest(epoch);else chart.timeScale().scrollToRealTime();};
new QWebChannel(qt.webChannelTransport,channel=>{
    bridge=channel.objects.viewport;
    bridge.config.connect(json=>reset(JSON.parse(json)));
    bridge.frame.connect(json=>receive(JSON.parse(json)));
    bridge.levels.connect(json=>drawLevels(JSON.parse(json)));
    bridge.ready();
});
