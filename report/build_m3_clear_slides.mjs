// Editable M3 presentation rebuilt from frozen measured results.
import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const workspaceDir=process.cwd();
const deckMode=process.env.M3_DECK_MODE || 'combined';
if(!['combined','main','extra'].includes(deckMode))throw new Error('M3_DECK_MODE must be combined, main or extra');
const moduleRoot=process.env.M3_NODE_MODULES, SKILL_DIR=process.env.M3_PRESENTATION_SKILL;
if(!moduleRoot || !SKILL_DIR || !process.env.M3_RUNTIME_PYTHON)throw new Error('Set the M3 presentation runtime environment variables.');
const require=createRequire(path.join(moduleRoot,'__entry__.js'));
process.env.RUNTIME_NODE_MODULES??=moduleRoot;
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(SKILL_DIR,'container_tools/artifact_tool_utils.mjs')).href);
const data=JSON.parse(await fs.readFile(process.env.M3_SUMMARY_PATH || 'report/m3_summary.json','utf8'));
if(!data.fmnist_learning || !data.m2_budget_context)throw new Error('Regenerate the completed M3 summary before building.');
const build=path.resolve(process.env.M3_BUILD_DIR || 'tmp/m3_story');
await fs.mkdir(build,{recursive:true});
const source=path.resolve(process.env.M3_SOURCE_PPTX || 'report/slides/m3_capacity.pptx');
const presentation=await PresentationFile.importPptx(await FileBlob.load(source));
const originalCount=presentation.slides.items.length;
if(Math.abs(presentation.slides.items[0].size.width-1280)>.1 || Math.abs(presentation.slides.items[0].size.height-720)>.1)throw new Error('Expected the existing M3 canvas.');
for(const [i,s] of presentation.slides.items.entries()){
 const p=await presentation.export({slide:s,format:'png',scale:1});
 await fs.writeFile(path.join(build,`before-${i+1}.png`),new Uint8Array(await p.arrayBuffer()));
}
// The requested redesign intentionally replaces the slides on the imported canvas.
// Native charts are authored anew from complete frozen JSON, rather than attaching
// old workbook references to changed series. The full baseline values remain in backup.
presentation.slides.delete(Array.from({length:originalCount},(_,i)=>i));
const C={ink:'#17352D',sub:'#486157',green:'#2F7656',blue:'#2463B5',paleBlue:'#8CAACB',orange:'#C47A2F',paper:'#F7F8F3',grid:'#DCE3DC',wash:'#E7EFE7',amber:'#FFF0CF',white:'#FFFFFF',gray:'#7A827D'};
const coreSource=`Sources: report/05_capacity.md; report/m3_summary.json; report/figures/M3_diagnoses_test.json. Original freeze: ${data.audit.freeze_commit}.`;
const extension=data.fmnist_learning;
const extensionSource=`Sources: report/05b_fmnist_size.md; report/m3_fmnist_size_summary.json. Extension freeze: ${extension.audit.freeze_commit}.`;
function box(s,x,y,w,h,fill){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}});}
function text(s,value,x,y,w,h,size=26,bold=false,color=C.ink){
 const sh=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 sh.text=value;sh.text.style={fontFamily:'Arial',fontSize:size,bold,color};sh.text.insets=0;return sh;
}
function notes(s,body,sourceText=coreSource){s.speakerNotes.text=body+'\n'+sourceText+'\nNative chart values are snapshots of the frozen JSON at ten significant figures. Full precision remains in the report JSON.\nFashion-MNIST publisher: https://github.com/zalandoresearch/fashion-mnist';}
function page(title,subtitle='',backup=false){
 const s=presentation.slides.add();s.background.fill=C.paper;
 box(s,64,34,56,5,backup?C.orange:C.green);text(s,deckMode==='extra'?title.replace(/^Backup:/,'Extra:'):title,64,58,1152,68,42,true);
 if(subtitle)text(s,subtitle,66,138,1148,64,23,false,C.sub);
 const displayNumber=presentation.slides.items.length-(deckMode==='extra'?9:0);
 text(s,String(displayNumber).padStart(2,'0'),1166,672,50,25,17,false,C.sub);return s;
}
function foot(s,value){text(s,value,66,659,1070,42,17,false,C.sub);}
function takeaway(s,value){box(s,64,589,1152,54,C.wash);text(s,value,80,599,1120,40,24,true,C.green);}
function rail(s){box(s,870,220,2,340,C.grid);}
function stat(s,label,value,y,{size=35,color=C.ink}={}){text(s,label,900,y,300,34,21,false,C.sub);text(s,value,900,y+36,300,62,size,true,color);}
function series(name,values,fill){return {name,values:values.map(v=>Number(v.toPrecision(10))),smooth:false,fill,line:{fill,width:3},marker:{symbol:'circle',size:6,fill}};}
const chartOwners=[],tableOwners=[];
function chart(s,categories,seriesData,yTitle,{xTitle='Hidden units m (log-spaced)',percent=false,max=null,x=54,y=214,w=800,h=350,type='line',legend=true}={}){
 const c=s.charts.add(type,{position:{left:x,top:y,width:w,height:h},categories,series:seriesData,lineOptions:{smooth:false},
 barOptions:{direction:'column',grouping:'clustered',gapWidth:100},hasLegend:legend,
 legend:{position:'bottom',overlay:false,textStyle:{typeface:'Arial',fontSize:18}},titlePlacement:'none',chartFill:C.paper,plotAreaFill:C.paper,
 xAxis:{textStyle:{typeface:'Arial',fontSize:19},title:{text:xTitle,textStyle:{typeface:'Arial',fontSize:20}}},
 yAxis:{title:{text:yTitle,textStyle:{typeface:'Arial',fontSize:20}},numberFormatCode:percent?'0%':'0.000',textStyle:{typeface:'Arial',fontSize:18},majorGridlines:{fill:C.grid,width:1},min:0,...(max!==null?{max}:percent?{max:1}:{})}});
 applyPresentationChartFont(c,{fontFamily:'Arial'});chartOwners.push(presentation.slides.items.length);return c;
}
function table(s,values,{x=64,y=220,w=1152,h=300,widths,size=24}={}){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});
 t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({textStyle:{fontFamily:'Arial',fontSize:size,color:C.ink},margins:{left:10,right:10,top:6,bottom:6}});
 t.cells.block({row:0,column:0,rowCount:1,columnCount:values[0].length}).assign({fill:C.wash,textStyle:{fontFamily:'Arial',fontSize:size,bold:true,color:C.ink}});
 tableOwners.push(presentation.slides.items.length);return t;
}
async function image(s,source,{x=64,y=190,w=1152,h=400}={}){
 const bytes=await fs.readFile(path.resolve(source));
 return s.images.add({blob:new Uint8Array(bytes),contentType:'image/png',fit:'contain',position:{left:x,top:y,width:w,height:h}});
}
const sw=data.width.synthetic,fw=data.width.fmnist,da=data.diagnoses.cases;
const widths=sw.network.map(p=>String(p.width));
const f2csv=await fs.readFile('report/figures/F2_test.csv','utf8');
const f2lines=f2csv.split(/\r?\n/);
const networkCE=widths.map(width=>{
 const row=f2lines.find(line=>line.startsWith(`fmnist,network,${width},test,cross_entropy,`));
 if(!row)throw new Error(`Missing network cross-entropy for width ${width}`);
 return Number(row.split(',')[5]);
});
const logisticRow=f2lines.find(line=>line.startsWith('fmnist,linear,0,test,cross_entropy,'));
if(!logisticRow)throw new Error('Missing logistic cross-entropy');
const logisticCE=Number(logisticRow.split(',')[5]);
{
 const s=presentation.slides.add();s.background.fill=C.ink;
 text(s,'PROJECT 9 / M3',70,63,1100,40,25,true,'#BFD9C7');
 text(s,'When do wider networks\nand more data help?',68,157,1140,196,61,true,C.white);
 text(s,'Neural-network capacity and generalization',72,378,1100,62,31,false,'#DBE8DE');
 box(s,72,482,1136,2,'#547166');
 text(s,'FOUR COMPARISONS',72,523,510,34,22,true,'#BFD9C7');
 text(s,'Width and sample size on two datasets',72,569,530,76,29,false,C.white);
 text(s,'TWO DIAGNOSES',710,523,490,34,22,true,'#BFD9C7');
 text(s,'D1: narrow synthetic student\nD5: narrow clothing classifier',710,569,490,88,28,false,C.white);
 notes(s,'Opening: I study when adding hidden units or training examples improves generalization. Four controlled comparisons describe trends. Two diagnoses investigate whether narrow models perform poorly because of limited representation or unfinished optimization. The implementation is NumPy, on a fixed 16-unit teacher regression problem and Fashion-MNIST. The Fashion-MNIST size sweep is now complete as a separate extension.');
}
{
 const s=page('Four comparisons and two diagnoses','Change one variable at a time. D1 and D5 test explanations for poor narrow-model performance.');
 table(s,[['Dataset','Vary hidden width','Vary training size'],
 ['Synthetic regression','1, 4, 16, 64, 256\nFix n = 1,000','100, 1,000, 10,000\nFix width = 64'],
 ['Fashion-MNIST','1, 4, 16, 64, 256\nFix n = 1,000','300, 1,000, 3,000, 10,000\nFix width = 64']],{y:222,h:220,widths:[270,410,472],size:25});
 text(s,'Synthetic teacher',72,476,520,38,27,true,C.green);
 text(s,'20 Gaussian inputs\nFrozen 16-unit teacher and noisy target',72,523,540,70,23);
 text(s,'Fashion-MNIST',690,476,500,38,27,true,C.green);
 text(s,'Clothing images and 10 classes\nTrain-fitted 64-component PCA',690,523,520,70,23);
 foot(s,'3 data samples × 2 initializations. 50-epoch validation pilot. Choices frozen before test evaluation.');
 notes(s,'My part studies how network width and training-set size affect performance on new examples. Width means the number of neurons in the single hidden layer. I also ran D1 and D5 to see whether narrow models benefited more from extra width or extra training. Synthetic inputs are 20 independent standard-normal draws. A randomly initialized 16-unit teacher is frozen, produces a clean answer, and Gaussian noise is added. Fashion-MNIST predicts ten clothing categories after training-fitted PCA. Each cell uses three data seeds and two initializations. Learning rates use a 50-epoch validation pilot and choices are frozen before test evaluation.');
}
{
 const s=page('Synthetic: better fit can accompany worse test MSE','Question: Does more hidden capacity improve predictions on unseen samples?  Training size n = 1,000.');
 chart(s,widths,[series('Network train',sw.network.map(p=>p.train.mean),C.paleBlue),series('Network test',sw.network.map(p=>p.test.mean),C.blue),series('Ridge test',sw.linear.map(p=>p.test.mean),C.green),series('Noise floor',widths.map(()=>data.noise_variance),C.gray)],'MSE (lower is better)',{max:.20});
 rail(s);stat(s,'Train MSE, width 1 to 256','0.0837 to 0.0017',230,{color:C.green});stat(s,'Test MSE, width 1 to 256','0.0874 to 0.1436',355,{color:C.blue});
 text(s,'At width 256: random-features\ntest MSE = 0.0897',900,498,300,70,22,false,C.sub);
 takeaway(s,'More width improves sample fit. It does not guarantee lower test error.');
 foot(s,'The noise floor is MSE from unavoidable label noise. Curves show means, not confidence intervals.');
 notes(s,'Width changes the hidden nonlinear features. There are 22m+1 synthetic parameters. Hold n=1000, teacher, samples and seed pairs fixed, with validation-selected rates per width. The teacher has 16 tanh units in dimension 20. MSE averages squared prediction errors. Noise variance is '+data.noise_variance+'. The endpoints show lower train MSE alongside higher test MSE. Test MSE is not monotonic at every width: it peaks at 64 on this grid. All random-feature width values remain in the baseline appendix, avoiding compression of this chart by large narrow random-feature errors. No main network met strict convergence, so the comparison is budget-conditioned.');
}
{
 const s=page('Fashion-MNIST: width improves test accuracy','Metric caveat: logistic regression retains lower cross-entropy. Fix n = 1,000 and PCA dimension = 64.');
 text(s,'Accuracy: higher is better',66,204,550,34,23,true,C.green);
 chart(s,widths,[series('Network train',fw.network.map(p=>p.train.mean),C.paleBlue),series('Network test',fw.network.map(p=>p.test.mean),C.blue),series('Random features',fw.random_features.map(p=>p.test.mean),C.orange),series('Logistic test',fw.linear.map(p=>p.test.mean),C.green)],'Accuracy',{percent:true,x:54,y:238,w:550,h:310});
 text(s,'Cross-entropy: lower is better',660,204,550,34,23,true,C.green);
 chart(s,widths,[series('Network test',networkCE,C.blue),series('Logistic test',widths.map(()=>logisticCE),C.green)],'Cross-entropy',{max:2.0,x:650,y:238,w:550,h:310});
 takeaway(s,'Width 256 reaches 79.8% accuracy. Logistic regression retains lower cross-entropy.');
 foot(s,'Logistic accuracy = 78.6%. Means alone do not establish a statistically clear accuracy advantage.');
 notes(s,'On Fashion-MNIST, test accuracy improved as we widened the network. The widest model reached 79.8% mean test accuracy, compared with 78.6% for logistic regression. Logistic regression still had lower cross-entropy at every width. So the widest network picked the correct class slightly more often, while logistic regression scored better on the probability assigned to the true class. Training accuracy reaches 100% at widths 64 and 256. This tells us that the effect of width depends on the task and the metric. Next I kept the architecture fixed and changed how much data it received.');
}
{
 const p=data.learning;
 const s=page('Synthetic: the largest sample gives the lowest test MSE','Question: Does more training data help a fixed-width model?  Hidden width m = 64.');
 chart(s,p.map(v=>String(v.n)),[series('Network',p.map(v=>v.network.mean),C.blue),series('Random features',p.map(v=>v.random_features.mean),C.orange),series('Ridge',p.map(v=>v.linear.mean),C.green),series('Noise floor',p.map(()=>data.noise_variance),C.gray)],'Test MSE (lower is better)',{xTitle:'Training size n (log-spaced)',max:.20});
 rail(s);stat(s,'n = 100','0.1442',226,{color:C.blue});stat(s,'n = 1,000','0.1753',340,{color:C.blue});stat(s,'n = 10,000','0.0567',454,{color:C.green});
 takeaway(s,'The middle point is worse. Three sizes do not establish a smooth scaling law.');
 foot(s,'Same network rate across n. Larger samples cost more per epoch and can hit the compute ceiling earlier.');
 notes(s,'Hidden width stays at 64 and the rate selected at n=1000 is reused. The observed network test MSE values are 0.1442, 0.1753 and 0.0567. Do not replace the measured middle point with an expected monotone curve. At n=10000 network MSE is below ridge at 0.0835. Three sizes do not locate an exact crossover or establish a 1/n scaling law. The n=10000 network reaches its MAdd ceiling at 399 epochs, while smaller samples reach 1000. Data and recorded optimization limits both matter.');
}
{
 const p=extension.points;
 const s=page('Fashion-MNIST: more images improve both test metrics','Fix hidden width m = 64. The extension evaluates the complete train-fitted pipeline.');
 text(s,'Accuracy: higher is better',66,204,550,34,23,true,C.green);
 chart(s,p.map(v=>String(v.n)),[series('Network',p.map(v=>v.network.test.accuracy.mean),C.blue),series('Random features',p.map(v=>v.random_features.test.accuracy.mean),C.orange),series('Logistic',p.map(v=>v.linear.test.accuracy.mean),C.green)],'Test accuracy',{xTitle:'Training images n',percent:true,x:54,y:238,w:550,h:310});
 text(s,'Cross-entropy: lower is better',660,204,550,34,23,true,C.green);
 chart(s,p.map(v=>String(v.n)),[series('Network',p.map(v=>v.network.test.cross_entropy.mean),C.blue),series('Random features',p.map(v=>v.random_features.test.cross_entropy.mean),C.orange),series('Logistic',p.map(v=>v.linear.test.cross_entropy.mean),C.green)],'Test cross-entropy',{xTitle:'Training images n',max:2.5,x:650,y:238,w:550,h:310});
 takeaway(s,'300 to 10,000 images: accuracy 73.4% to 82.8%, cross-entropy 1.047 to 0.772.');
 foot(s,'PCA is refitted at each size. This exploratory extension reuses the official test set. 0/24 networks converged.');
 notes(s,'I went back to Fashion-MNIST to see what happens when we change training size on real images. At width 64, going from 300 to 10,000 images raised mean test accuracy from 73.4% to 82.8% and lowered cross-entropy from 1.05 to 0.77. The paired endpoint intervals exclude zero. We refitted PCA at each size, so this result describes the whole training pipeline. We also reused the official test set after the original study, so I treat this as exploratory. All 24 network fits remained capped.',extensionSource);
}
{
 const s=page('D1: Is the synthetic student too narrow?','Representation hypothesis: four hidden units may limit fit to a fixed 16-unit teacher.');
 text(s,'Setup: synthetic regression, n = 10,000, base width = 4',66,205,1140,42,25,true,C.green);
 const rows=[['Controlled condition','Train MSE','Test MSE'],...[
 ['D1_base','4 units, 1,000 epochs'],['D1_width16','16 units, same epochs'],['D1_width32','32 units, same epochs'],['D1_more_steps','4 units, 10,000 epochs'],['D1_more_data','4 units, 20,000 samples']].map(([k,label])=>[label,da[k].train.mean.toFixed(4),da[k].evaluation.mean.toFixed(4)])];
 table(s,rows,{y:266,w:776,h:282,widths:[416,180,180],size:24});
 rail(s);stat(s,'Widening from 4 to 16 units','0.0711 to 0.0528',262,{color:C.green,size:32});
 text(s,'Both widening variants improve test MSE.',900,384,300,90,24);
 text(s,'Extra epochs or data:\nno clear improvement',900,489,300,72,22,false,C.sub);
 takeaway(s,'Widening helps under these budgets. The representation diagnosis remains provisional.');
 foot(s,'The narrow-model rate stays fixed. Equal epochs do not equalize compute. Strict convergence is unmet.');
 notes(s,'D1 is a controlled diagnosis. The proposed cause is insufficient representation in a four-unit student learning a fixed 16-unit teacher. A width-16 student can express the teacher, but smaller networks may approximate it. Widening is compared against ten times the epochs and twice the samples. Rate is held at the narrow model choice. Widening to 16/32 lowers test MSE with paired intervals excluding zero. More-step and more-data intervals include zero, so their improvement is not established at three data replications, without proving the effects exactly zero. None of the diagnostic variants meets the full-gradient convergence criterion. Optimization is therefore not ruled out. Wider fixed-epoch models also spend more compute. The diagnosis is consistent with a representation limitation, not a proof of representation as the sole cause.');
}
{
 const s=page('D5: Is the classifier’s hidden layer too narrow?','Fashion-MNIST, n = 1,000: two hidden units, ten classes. Compare widening with 10 times more epochs.');
 chart(s,['2 hidden units','2 units, 10× epochs','16 hidden units'],[series('Test accuracy',['D5_base','D5_more_steps','D5_width16'].map(k=>da[k].accuracy.test.mean),C.blue)],'Test accuracy',{xTitle:'Controlled condition',percent:true,type:'bar',legend:false,x:54,y:242,w:590,h:308});
 table(s,[['Condition','Train CE','Test CE'],...[
 ['D5_base','2 hidden units'],['D5_more_steps','2 units, 10× epochs'],['D5_width16','16 hidden units']].map(([k,label])=>[label,da[k].train.mean.toFixed(3),da[k].evaluation.mean.toFixed(3)])],{x:694,y:258,w:522,h:222,widths:[250,136,136],size:24});
 text(s,'CE = cross-entropy, lower is better\nIt scores the full predicted probabilities.',700,494,508,68,22,false,C.sub);
 takeaway(s,'Widening raises test accuracy from 36.3% to 72.9%. Test-loss change remains uncertain.');
 foot(s,'Same rate across variants. Test CE change: +0.119, 95% CI [−0.206, 0.443]. No variant converged.');
 notes(s,'D5 tests a narrow-representation hypothesis in classification. The base has two hidden units, ten logits and n=1000. Widen to 16 units at the same rate and 1000 epochs. The negative control keeps two units and trains 10000 epochs. Test accuracy is 36.2567%, 36.0333% and 72.9367%. Widening improves train CE from 1.2611 to 0.2144 and test accuracy, while mean test CE changes from 1.4693 to 1.5880. The test-CE change interval includes zero. Accuracy counts correct top labels; CE scores probability assignments and penalizes confident errors. Two hidden units can produce ten logits, so two being less than ten is not a mathematical impossibility proof. A rate chosen for the narrow model may be unsuitable for a wider model, and capped training leaves optimization unresolved.');
}
{
 const s=page('What these experiments support');
 const items=[['01','Width changes fitting','Better training fit can accompany worse test error.'],['02','More data can improve generalization','Fashion-MNIST improves across four sizes. The synthetic curve is irregular.'],['03','Diagnosis needs controls and optimization evidence','D1 widening lowers MSE. D5 widening improves accuracy, with uncertain test-loss change.']];
 items.forEach(([n,title,body],i)=>{const y=188+i*121;text(s,n,66,y,70,55,38,true,C.green);text(s,title,158,y,1038,44,30,true);text(s,body,160,y+49,1036,67,25,false,C.sub);});
 box(s,64,573,1152,70,C.amber);text(s,'Strict convergence: 0/72 original main networks and 0/24 extension networks',80,593,1118,42,25,true);
 foot(s,'These are finite-budget findings. Detailed figures and numerical evidence are in extra.pptx.');
 notes(s,'Coming back to the opening question, widening helped the narrow models in our diagnostic runs. The largest training sets gave the best test results in both size sweeps. But all 72 main networks stopped at an epoch or compute limit before meeting both convergence checks, and the extension also had zero converged networks. So we know what helped under the settings we tested. Whether another optimization setup could get more out of the narrow models remains open. The safe conclusion is that width, data, optimization and evaluation metric must be interpreted together.');
}
{
 const context=data.m2_budget_context;
 const s=page('Backup: M2’s fixed-compute study','Synthetic n = 1,000. Test excess risk subtracts the same noise variance. Lower is better.',true);
 await image(s,'report/figures/F9_budgets.png',{x:64,y:174,w:1152,h:392});
 text(s,'Width 64: more SGD compute lowered training MSE but raised test excess risk.',70,581,1138,45,27,true,C.green);
 foot(s,'GD converged for 8/30 networks and 6/6 linear fits. This does not establish M3 SGD convergence.');
 notes(s,'Backup context from M2, not an additional M3 result. Its 114 models have checked frozen training digests. At width 64, more SGD compute lowers train MSE from 0.03055 to 0.00584 while increasing test excess risk from 0.04605 to 0.11124. The 14/36 GD total includes 8/30 networks and 6/6 linear fits. GD/SGD differ in rate, momentum, batching and stopping, so do not isolate training time as the cause. Source: report/08_compute_budgets.md, analysis/m2_frozen_runs.json, analysis/m2_test_audit.json. M2 freeze '+context.freeze_commit+'.');
}
{
 const s=page('Backup: paired evidence for D1 and D5','Change = intervention minus the corresponding narrow base. A negative loss change is better.',true);
 const labels=[['D1_width16','D1: 4 to 16 units','MSE'],['D1_width32','D1: 4 to 32 units','MSE'],['D1_more_steps','D1: 10 times the epochs','MSE'],['D1_more_data','D1: twice the samples','MSE'],['D5_width16','D5: 2 to 16 units','CE'],['D5_more_steps','D5: 10 times the epochs','CE']];
 table(s,[['Controlled change','Metric','Mean change','Paired 95% CI'],...labels.map(([k,label,metric])=>{const d=da[k].paired_difference_from_base;return [label,metric,d.mean.toFixed(5),`[${d.ci95.map(v=>v.toFixed(5)).join(', ')}]`];})],{y:224,h:334,widths:[416,116,220,400],size:24});
 text(s,'Three paired data-seed means, after averaging two initializations per sample',70,594,1138,47,25,true,C.green);
 foot(s,'Exploratory t intervals, two degrees of freedom, no multiplicity correction. Capped fits limit causal attribution.');
 notes(s,'For each data seed, average the two initializations, then subtract the narrow base from the intervention. The 95% t interval is mean difference plus/minus 4.30265 times sample SD divided by sqrt(3). There are three independent data replications, not six independent datasets. D1 widening intervals exclude zero. D1 controls and D5 test-CE intervals include zero. This does not establish their loss differences, nor does it prove the effects exactly zero.');
}
{
 const s=page('Backup: baseline comparisons across all widths','Test means at n = 1,000. Regression uses MSE. Classification uses accuracy in percent.',true);
 const rows=[['Task and metric','Width','Network','Random features','Ridge / logistic']];
 for(const [task,models,scale,label] of [['synthetic',sw,1,'Synthetic MSE'],['fmnist',fw,100,'Fashion accuracy (%)']])for(let i=0;i<models.network.length;i++)rows.push([label,String(models.network[i].width),(models.network[i].test.mean*scale).toFixed(task==='synthetic'?4:2),(models.random_features[i].test.mean*scale).toFixed(task==='synthetic'?4:2),(models.linear[i].test.mean*scale).toFixed(task==='synthetic'?4:2)]);
 table(s,rows,{y:211,h:420,widths:[270,100,242,270,270],size:18});
 foot(s,'Lower MSE and higher accuracy are better. The report contains data-seed SDs, initialization SDs and paired loss intervals.');
 notes(s,'The full random-feature and linear baseline values are retained here. The synthetic main chart focuses on train/test and ridge/noise levels instead of compressing its scale with large narrow random-feature errors. Data and train-fitted preprocessing match per cell. Random features reuse the network rate with no independent LR pilot, limiting feature-learning claims through possible optimization differences.');
}
{
 const s=page('Backup: complete reported F2 figure','All network, random-feature, linear and constant references, including the original scales and legends.',true);
 await image(s,'report/figures/F2_test.png',{x:48,y:180,w:1184,h:350});
 text(s,'Bands show ±1 data-seed SD after averaging initializations. They are not confidence intervals.',70,558,1140,52,25,true,C.green);
 foot(s,'Source: report/figures/F2_test.png and F2_test.csv. Synthetic and Fashion-MNIST both use n = 1,000.');
 notes(s,'Use this slide if an examiner asks for the complete original F2 evidence. The main slides use focused editable charts to avoid the compression caused by large narrow random-feature errors. The numerical values and seed protocol are identical.');
}
{
 const s=page('Backup: D1 training and gradient traces','The dotted lines show the MSE noise floor and the gradient-ratio threshold 0.001.',true);
 await image(s,'report/figures/M3_D1_traces.png',{x:64,y:178,w:1152,h:390});
 text(s,'Widening improves the training fit. Gradient ratios remain far above the strict threshold.',70,584,1140,48,26,true,C.green);
 foot(s,'Means average initializations within each data seed. Fixed budgets do not certify convergence.');
 notes(s,'Use this slide to explain why D1 supports but does not prove a representation diagnosis. Width 16 and 32 achieve lower training loss. The narrow more-steps control remains near its earlier plateau. All gradient ratios stay above 0.001, so strict convergence is unresolved.');
}
{
 const s=page('Backup: D5 training and gradient traces','Widening reduces training cross-entropy. Extra epochs for the narrow model leave a much higher fit loss.',true);
 await image(s,'report/figures/M3_D5_traces.png',{x:64,y:178,w:1152,h:390});
 text(s,'Training fit improves after widening. Strict convergence remains unresolved.',70,584,1140,48,26,true,C.green);
 foot(s,'D5 test accuracy improves after widening. The paired test cross-entropy change remains uncertain.');
 notes(s,'Use this slide if asked how D5 training differs across variants. Width 16 reaches much lower training cross-entropy than the two-unit base or its ten-times-longer control. Gradient ratios remain above the strict threshold. Accuracy and test cross-entropy must still be reported separately.');
}
for(const [i,s] of presentation.slides.items.entries()){
 const p=await presentation.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(build,`slide-${i+1}.png`),new Uint8Array(await p.arrayBuffer()));
}
if(deckMode==='main')presentation.slides.delete(Array.from({length:6},(_,i)=>14-i));
if(deckMode==='extra')presentation.slides.delete(Array.from({length:9},(_,i)=>8-i));
const candidatePath=path.join(build,'candidate.pptx');await(await PresentationFile.exportPptx(presentation)).save(candidatePath);
const finalPath=path.resolve(process.env.M3_FINAL_PPTX || 'report/slides/m3_capacity.pptx');await fs.mkdir(path.dirname(finalPath),{recursive:true});
const unique=a=>[...new Set(a)];
const first=deckMode==='extra'?10:1,last=deckMode==='main'?9:15,offset=deckMode==='extra'?9:0;
const selectedCharts=unique(chartOwners).filter(n=>n>=first&&n<=last).map(n=>n-offset);
const selectedTables=unique(tableOwners).filter(n=>n>=first&&n<=last).map(n=>n-offset);
const expectedCount=deckMode==='combined'?15:deckMode==='main'?9:6;
const result=await finalizePresentation({workspaceDir,candidatePath,finalPath,pythonExecutable:process.env.M3_RUNTIME_PYTHON,
 integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...selectedTables.flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:expectedCount,requiredNativeTableOwnerSlides:selectedTables,requiredNativeChartOwnerSlides:selectedCharts,materializeLiteralChartWorkbooks:true,verifyArtifactToolImport:true,fontPolicy:{basis:'design',families:['Arial']},receiptPath:path.join(build,'validation.json')});
console.log(JSON.stringify({finalPath:result.finalPath,receiptPath:result.receiptPath,slides:presentation.slides.items.length,charts:selectedCharts,tables:selectedTables}));
