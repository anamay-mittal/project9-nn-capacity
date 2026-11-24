// Editable M3 presentation rebuilt from frozen measured results.
import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const workspaceDir=process.cwd();
const moduleRoot=process.env.M3_NODE_MODULES, SKILL_DIR=process.env.M3_PRESENTATION_SKILL;
if(!moduleRoot || !SKILL_DIR || !process.env.M3_RUNTIME_PYTHON)throw new Error('Set the M3 presentation runtime environment variables.');
const require=createRequire(path.join(moduleRoot,'__entry__.js'));
process.env.RUNTIME_NODE_MODULES??=moduleRoot;
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(SKILL_DIR,'container_tools/artifact_tool_utils.mjs')).href);
const data=JSON.parse(await fs.readFile(process.env.M3_SUMMARY_PATH || 'report/m3_summary.json','utf8'));
if(!data.fmnist_learning || !data.m2_budget_context)throw new Error('Regenerate the completed M3 summary before building.');
const build=path.resolve(process.env.M3_BUILD_DIR || 'tmp/project_deck');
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
 box(s,64,34,56,5,backup?C.orange:C.green);text(s,title,64,58,1152,68,42,true);
 if(subtitle)text(s,subtitle,66,138,1148,64,23,false,C.sub);
 text(s,String(presentation.slides.items.length).padStart(2,'0'),1166,672,50,25,17,false,C.sub);return s;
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
const comp=JSON.parse(await fs.readFile('report/project_completion_summary.json','utf8'));
const threshold=JSON.parse(await fs.readFile('analysis/m5_thresholds.json','utf8')).thresholds;
const grad=JSON.parse(await fs.readFile('results/gradcheck_study/study.json','utf8'));
const sw=data.width.synthetic,fw=data.width.fmnist,dx=comp.diagnoses;
const projectSource=`Sources: report/REPORT.md; report/project_completion_summary.json; report/m3_summary.json; analysis/m5_thresholds.json. Completion freeze ${comp.audit.freeze_commit}. Original M2/M3 freezes remain separate.`;
const P=(s,b)=>notes(s,b,projectSource);
const pct=x=>(100*x).toFixed(1)+'%';
const f=(x,n=4)=>Number(x).toFixed(n);
const cellLabels={synthetic_overfit:'Synthetic / small',synthetic_balanced:'Synthetic / balanced',fmnist_overfit:'Fashion / small',fmnist_balanced:'Fashion / balanced'};
const cells=Object.keys(comp.regularization);
// 1
{
 const s=presentation.slides.add();s.background.fill=C.ink;
 text(s,'PROJECT 9',72,66,1100,42,26,true,'#BFD9C7');
 text(s,'Capacity, fitting\nand generalization',68,158,1140,190,64,true,C.white);
 text(s,'One-hidden-layer networks built in NumPy',72,391,1110,62,32,false,'#DBE8DE');
 box(s,72,494,1136,2,'#547166');
 text(s,'Correct gradients',74,539,340,43,29,true,C.white);
 text(s,'Controlled comparisons',460,539,380,43,29,true,C.white);
 text(s,'Measured limitations',900,539,310,43,29,true,C.white);
 text(s,'Synthetic teacher and Fashion-MNIST. Validation-selected models, frozen before test evaluation.',74,608,1120,70,24,false,'#DBE8DE');
 P(s,'Open with the distinction between fitting the observed sample and learning a relationship that predicts unseen data. The project covers all retained reduced-scope questions, including the original M3 work, M5 H1 grid, and the completion regularization/diagnosis/held-out studies. H2/F12 remains dropped.');
}
// 2
{
 const s=page('Five questions, one controlled pipeline','Each result is a measured comparison. Training performance alone does not answer the generalization question.');
 table(s,[['Question','Controlled evidence'],['Are the gradients correct?','Finite differences and planted bugs'],['What do width and data change?','Four capacity and learning-curve comparisons'],['What does regularization change?','A: unregularized, B: weight decay, C: early stopping'],['Can the model fit random assignments?','Fit time and clean-label test performance'],['Why does a model perform poorly?','D1, D2, D4, D5 and D6 with negative controls']],{y:222,h:390,widths:[500,652],size:25});
 foot(s,'Three data samples and two initializations per configuration. Uncertainty is computed over the three data-seed means.');
 P(s,'This is the roadmap for the whole group, rather than only M3. The reduced plan retains the model/gradient study, width/data sweeps, three regularization arms in overfit/balanced cells, randomized targets, compute budgets and five diagnostic cases. The original M5 H1 ruler is retained with its budget qualification.');
}
// 3
{
 const s=page('The model learns nonlinear hidden features','One hidden layer. Regression predicts a real number; Fashion-MNIST predicts ten class probabilities.');
 const xs=[72,478,888],labels=['Input x','m hidden units','Prediction'];
 labels.forEach((label,i)=>{box(s,xs[i],230,320,88,C.wash);text(s,label,xs[i]+18,251,284,52,32,true,C.green);});
 box(s,392,271,86,3,C.green);box(s,798,271,90,3,C.green);
 text(s,'20 synthetic features\n64 PCA image features',84,343,320,95,27);
 text(s,'h = tanh(W₁x + b₁)',480,343,340,70,29,true);
 text(s,'z = W₂h + b₂',898,343,310,70,29,true);
 text(s,'Regression: half-MSE\nClassification: cross-entropy',74,474,540,100,30);
 text(s,'L2 penalizes W₁ and W₂\nSGD uses momentum 0.9',694,474,510,100,30);
 takeaway(s,'Width expands the function class. Successful optimization and generalization require evidence.');
 foot(s,'Parameter count: synthetic 22m+1; Fashion-MNIST 75m+10. The report gives the full backpropagation derivation.');
 P(s,'Weights are stored with rows as receiving units. Forward pass: A=XW1^T+b1, H=tanh(A), Z=HW2^T+b2. Output gradient is (Z-Y)/n for regression or (softmax(Z)-Y)/n for classification. Backpropagate through tanh using 1-H^2, then add lambda times each weight matrix. Biases are not penalized. Larger m can express previous functions by giving an additional unit zero output weight, but this does not guarantee SGD finds an optimum. Glorot and Bengio 2010: https://proceedings.mlr.press/v9/glorot10a.html');
}
// 4
{
 const s=page('Gradient checks pass across both tasks','Central finite differences, float64, step 0.00001. Stacked and every parameter-block error must pass.');
 const rows=[['Task','Activation','Max stacked error','Passed']];
 for(const task of ['regression','classification'])for(const activation of ['tanh','relu']){
  const group=grad.baseline.filter(r=>r.task===task && r.activation===activation);
  rows.push([task,activation,Math.max(...group.map(r=>r.rel_error.max)).toExponential(2),`${group.reduce((n,r)=>n+r.n_passed,0)}/40`]);
 }
 table(s,rows,{y:235,w:786,h:270,widths:[210,170,250,156],size:24});
 rail(s);stat(s,'Baseline checks','160 / 160',244,{size:43,color:C.green});stat(s,'Tolerance','10⁻⁷',378,{size:45,color:C.blue});
 takeaway(s,'Measured checks support the derivatives; optimizer and pipeline behavior need separate tests.');
 foot(s,'ReLU draws avoid activation kinks. Reliability curves and planted-bug detection are retained in F1 and the report.');
 P(s,'The small verification network uses d=5,m=3,n=4, with k=1 regression or k=3 classification. Each row pools lambda=0 and lambda=.01, twenty draws each. The maximum parameter-block error is about 3.3e-10. Step-size and precision studies separate truncation from rounding error. A dropped regularizer cannot be detected at lambda zero; optimizer bugs are outside a loss-gradient check. Optional PyTorch cross-checks are skipped when that package is absent.');
}
// 5
{
 const s=page('Separate data, capacity and model selection','Preprocessing and hyperparameter choices use training/validation data. Only the guarded evaluator reads test sets.');
 table(s,[['Dataset','Width comparison','Training-size comparison'],['Synthetic','1, 4, 16, 64, 256 units\nn = 1,000','n = 100, 1,000, 10,000\n64 units'],['Fashion-MNIST','1, 4, 16, 64, 256 units\nn = 1,000','n = 300, 1,000, 3,000, 10,000\n64 units']],{y:222,h:220,widths:[250,420,482],size:25});
 text(s,'Same samples within a cell',72,479,540,42,29,true,C.green);
 text(s,'Network, random features and linear baseline',72,529,540,69,25);
 text(s,'Train-fitted image preprocessing',690,479,510,42,29,true,C.green);
 text(s,'Standardization and 64-component PCA',690,529,510,69,25);
 foot(s,'Validation: 1,000 synthetic or 5,000 images. Test: 20,000 synthetic or the official 10,000 images.');
 P(s,'Training data and initialization/minibatch order have separate seeds. For Fashion-MNIST, each training subset fits its own standardization and PCA; this is also reused by all baselines in that cell. Sample-size changes therefore measure the fitted pipeline, not a fixed representation. The original 50-epoch pilot selects rates per task/width. Additional completion choices use validation only and are frozen in their own committed manifest. The holdout has been reused across stages, so later studies are exploratory.');
}
// 6
{
 const s=page('Synthetic: better fit can accompany worse test MSE','Question: Does widening improve predictions on unseen samples? Fix n = 1,000.');
 const x=sw.network.map(p=>String(p.width));
 chart(s,x,[series('Network train',sw.network.map(p=>p.train.mean),C.paleBlue),series('Network test',sw.network.map(p=>p.test.mean),C.blue),series('Ridge test',sw.linear.map(p=>p.test.mean),C.green),series('Noise floor',x.map(()=>data.noise_variance),C.gray)],'MSE (lower is better)',{max:.20});
 rail(s);stat(s,'Train MSE, width 1 to 256','0.0837 to 0.0017',230,{color:C.green});stat(s,'Test MSE, width 1 to 256','0.0874 to 0.1436',365,{color:C.blue});
 takeaway(s,'More width improves sample fit. It does not guarantee lower test error.');
 foot(s,'The fixed teacher has 16 tanh units. The noise floor is approximately 0.04797 MSE.');
 P(s,'The original M3 width study is preserved. The test curve is not monotone over every width: it peaks at 64 and declines at 256 on this grid. Random-feature values are in the report and M3 backup deck; at 256 its MSE is .0897, versus network .1436 and ridge .0856. The chart focuses its scale on train/test, ridge and noise. Strict convergence was not established for any original main network.');
}
// 7
{
 const s=page('Fashion-MNIST: wider models improve test accuracy','Question: Do more hidden units help classification? Fix n = 1,000, PCA dimension 64.');
 chart(s,fw.network.map(p=>String(p.width)),[series('Network train',fw.network.map(p=>p.train.mean),C.paleBlue),series('Network test',fw.network.map(p=>p.test.mean),C.blue),series('Random features',fw.random_features.map(p=>p.test.mean),C.orange),series('Logistic',fw.linear.map(p=>p.test.mean),C.green)],'Accuracy',{percent:true});
 rail(s);stat(s,'Test accuracy, width 1 to 256','19.6% to 79.8%',230,{color:C.blue});stat(s,'Training accuracy at width 256','100%',365,{size:48,color:C.green});
 takeaway(s,'Training reaches 100%. The remaining test gap still matters.');
 foot(s,'Logistic test mean is 78.6%. Means alone do not establish a clear advantage over the baseline.');
 P(s,'The network reaches mean test accuracy 79.7617% at width 256, while training accuracy is 100%. Random features reach 78.0683% and logistic 78.60% on matching data. Accuracy and cross-entropy describe different qualities of prediction. The convergence and random-feature rate-tuning limitations are retained.');
}
// 8
{
 const p=data.learning;const s=page('Synthetic: the largest sample has the lowest test MSE','Question: Does more data help a fixed-width model? Fix hidden width 64.');
 chart(s,p.map(r=>String(r.n)),[series('Network',p.map(r=>r.network.mean),C.blue),series('Random features',p.map(r=>r.random_features.mean),C.orange),series('Ridge',p.map(r=>r.linear.mean),C.green),series('Noise floor',p.map(()=>data.noise_variance),C.gray)],'Test MSE',{xTitle:'Training size (log-spaced)',max:.20});
 rail(s);stat(s,'n = 100','0.1442',226,{color:C.blue});stat(s,'n = 1,000','0.1753',340,{color:C.blue});stat(s,'n = 10,000','0.0567',454,{color:C.green});
 takeaway(s,'The middle point is worse. Three sizes do not establish a smooth scaling law.');
 foot(s,'Same selected network rate across sizes. Larger samples change work per epoch and cap behavior.');
 P(s,'At n=10000 the mean network test MSE is below ridge .0835. This coarse curve does not locate an exact crossover or justify a 1/n law. The 10000-sample fit receives 399 epochs under its compute ceiling, versus 1000 for smaller samples.');
}
// 9
{
 const p=extension.points;const s=page('Fashion-MNIST: more images improve generalization','Question: Does more data help the fixed-width classifier? Fix hidden width 64.');
 chart(s,p.map(r=>String(r.n)),[series('Network',p.map(r=>r.network.test.accuracy.mean),C.blue),series('Random features',p.map(r=>r.random_features.test.accuracy.mean),C.orange),series('Logistic',p.map(r=>r.linear.test.accuracy.mean),C.green)],'Test accuracy',{xTitle:'Training images (categories)',percent:true});
 rail(s);stat(s,'300 to 10,000 images','73.4% to 82.8%',230,{color:C.blue});stat(s,'Network test cross-entropy','1.047 to 0.772',365,{color:C.green});
 takeaway(s,'The measured pipeline improves in both accuracy and probability-based loss.');
 foot(s,'PCA changes with sample size. This separately frozen extension uses the same official test set.');
 P(s,'The extension adds the missing fourth dataset/variable combination. Six pairs at each of four sizes yield 96 final models including baselines, after 360 logistic pilots. Network accuracy is 73.4250%,79.0917%,81.2400%,82.7533%. At n=10000 the network gets 399 epochs; smaller sizes get 1000. No extension network meets strict convergence. This is a pipeline learning curve, not fixed-representation or independent confirmatory evidence.');
}
// 10
{
 const s=page('Regularization uses three controlled arms','Question: Can smaller weights or validation stopping improve generalization in overfit and balanced cells?');
 table(s,[['Arm','Definition','Selection'],['A','Unregularized training','Fixed network rate and training cap'],['B','L2 penalty on both weight matrices','Lambda selected using validation only'],['C','Stop on validation, restore best weights','Patience 20, best checkpoint retained']],{y:225,h:300,widths:[90,520,542],size:26});
 text(s,'Synthetic: (n=100,m=256) and (n=1000,m=64)',72,555,1128,45,26,true,C.green);
 text(s,'Fashion-MNIST: (n=300,m=256) and (n=1000,m=64)',72,603,1128,45,26,true,C.green);
 foot(s,'B candidates: 0.0001, 0.001, 0.01, 0.1. Six attempts per candidate; no penalty is chosen using test loss.');
 P(s,'These are the four retained regularization cells. The full-plan combined arm and data-rich/sensitivity extras are excluded. B candidates use final-budget training and the selected checkpoints are reused. C restores its best weights even if a cap arrives before patience. Selected and trained epochs are distinct. Validation loss is unpenalized. Parameter norms and individual learning traces are retained in F5.');
}
// 11
{
 const s=page('Regularization effects depend on the cell','Test means compare the same six seed pairs. Synthetic loss is MSE; Fashion-MNIST loss is cross-entropy.');
 table(s,[['Cell','A test loss','B test loss','C test loss'],...cells.map(k=>[cellLabels[k],f(comp.regularization[k].A.test.mean),f(comp.regularization[k].B.test.mean),f(comp.regularization[k].C.test.mean)])],{y:228,h:290,widths:[372,260,260,260],size:26});
 const c=comp.regularization.fmnist_overfit.C;
 text(s,`Fashion small-cell C: selected epoch ${c.mean_selected_epoch.toFixed(1)}, trained to ${c.mean_epochs.toFixed(1)} on average`,72,553,1128,58,28,true,C.green);
 foot(s,'Paired intervals are in backup slide 21. An earlier selected checkpoint does not certify gradient convergence.');
 P(s,'The means are descriptive. The backup table and report show paired 95% intervals, rather than judging methods by means alone. Test intervals are over three data-seed differences after averaging initializations. Learning curves subtract the L2 term from B training objective before comparison with validation; selected weights and actual training cost are separately reported.');
}
// 12
{
 const p=comp.memorization.synthetic;const widths=[1,4,16,64,256];
 const get=(rho,split)=>widths.map(w=>p.find(r=>r.width===w && r.rho===rho).metrics[split].mean);
 const s=page('Fitting randomized targets differs from learning','Question: Can the same model fit noise while predicting clean held-out targets poorly? Synthetic n = 1,000.');
 chart(s,widths.map(String),[series('True train',get(0,'train'),C.paleBlue),series('True test',get(0,'test'),C.blue),series('Random train',get(1,'train'),'#E8BE87'),series('Random test',get(1,'test'),C.orange)],'MSE',{h:350});
 rail(s);const clean=p.find(r=>r.width===256 && r.rho===0),noise=p.find(r=>r.width===256 && r.rho===1);
 stat(s,'Width 256, random-target fits',`${noise.fit.fit_count} / 6`,230,{size:44,color:C.green});
 stat(s,'Random-target clean test MSE',f(noise.metrics.test.mean),365,{color:C.orange});
 takeaway(s,'Matched models can memorize training targets while predicting clean test targets poorly.');
 foot(s,'Matched study: max 1,000 epochs and 22.027 billion MAdds. The separate H1 grid uses 4.414 billion MAdds.');
 P(s,'These are new matched true/random-target fits, separate from the original M5 H1 grid. They use the same per-width rate, sample streams, seeds and nominal epoch/MAdd limits. The clean test target stays the teacher relationship. The report shows train and test panels separately at full scale. Fitting labels does not establish generalization, as investigated by Zhang et al. https://arxiv.org/abs/1611.03530');
}
// 13
{
 const p=comp.memorization.fashion;const s=page('Random training labels degrade clean-label test accuracy','Fashion-MNIST: width 256, n = 1,000, with matched seeds and budget limits.');
 chart(s,p.map(r=>String(r.rho)),[series('Clean test accuracy',p.map(r=>r.metrics.accuracy.test.mean),C.blue)],'Test accuracy',{percent:true,xTitle:'Training-label replacement fraction',x:54,y:235,w:610,h:330,legend:false});
 table(s,[['rho','Fits','First-fit epoch'],...p.map(r=>[String(r.rho),`${r.fit.fit_count}/6`,r.fit.fit_epochs.mean===null?'unreached':r.fit.fit_epochs.mean.toFixed(1)])],{x:718,y:258,w:498,h:230,widths:[100,120,278],size:25});
 takeaway(s,`At full randomization: ${pct(p[2].metrics.accuracy.test.mean)} clean-label accuracy, with ${p[2].fit.fit_count}/6 training fits`);
 foot(s,'Chance is 10% for ten classes. Replacement can coincidentally leave a label unchanged.');
 P(s,'First-fit epochs and elapsed seconds are recorded, including rho zero. Classification fit means 100% training accuracy at some epoch. The F8 report includes both epochs and elapsed seconds; times condition on reaching fit and depend on CPU load. Validation and test labels are never randomized. Non-fitting runs are censored rather than assigned zero fit time.');
}
// 14
{
 const p=comp.memorization.regularized_random_targets;
 const s=page('Does selected weight decay prevent fitting noise?','E4.3 reuses penalties selected on clean validation data. Randomization and seed pairs match across A and B.');
 chart(s,['Syn small','Syn balanced','FM small','FM balanced'],[
 series('A: unregularized',cells.map(k=>p.find(r=>r.cell===k && r.arm==='A').fit.fit_count/6),C.blue),
 series('B: selected L2',cells.map(k=>p.find(r=>r.cell===k && r.arm==='B').fit.fit_count/6),C.orange)],'Share fitting within budget',{percent:true,type:'bar',xTitle:'Cell',w:800,h:350});
 rail(s);text(s,'Selected penalties',900,235,300,42,25,true,C.green);
 cells.forEach((k,i)=>text(s,`${cellLabels[k]}: ${comp.selection.regularization[k].weight_decay}`,900,293+i*62,300,60,22));
 takeaway(s,'Selected L2 prevents reaching the fit criterion in all four randomized-target cells.');
 foot(s,'Classification fit: 100% train accuracy. Regression fit: MSE below 1% of realized training-target variance.');
 P(s,'This completes the randomized-target regularization comparison assigned to M4. Each cell uses six models at rho one for lambda zero and for its selected B penalty. The penalty is never strengthened after viewing random-label or test outcomes. Report fitting shares and clean-label test loss separately; All24 unregularized fits reach the criterion; no selected-L2 fit does. This is conditional on these penalties and training budgets, not an impossibility theorem.');
}
// 15
{
 const s=page('The memorization ruler depends on the training budget','H1: first passing tested width fits randomized targets in at least five of six runs.');
 chart(s,threshold.map(r=>String(r.n)),[series('Bracket midpoint',threshold.map(r=>(r.threshold_bracket[0]+r.threshold_bracket[1])/2),C.blue),series('Parameter heuristic n/22',threshold.map(r=>r.n/22),C.gray)],'Hidden width',{xTitle:'Training size (categories)',x:54,y:232,w:650,h:320});
 table(s,[['n','Observed bracket','First pass'],...threshold.map(r=>[String(r.n),`[${r.threshold_bracket.join(', ')}]`,String(r.first_passing_width)])],{x:754,y:263,w:462,h:220,widths:[102,210,150],size:23});
 takeaway(s,'At n=1,000, width 64 fits but width 256 fails under the same compute ceiling.');
 foot(s,'H1 ceiling: 4.414 billion MAdds. Wider models receive fewer updates. Three coarse brackets do not establish a scaling law.');
 P(s,'The original 108 H1 runs are preserved, including their non-monotonic n=1000 outcome. The plotted midpoint is descriptive, not an exact threshold. Its through-origin slope .04659 is close to n/22, but endpoint choices yield .03027 to .06291. All model classes are nested, while optimization outcomes at fixed budget need not be. H2/F12 is dropped. Belkin et al. motivates double-descent context, not a claim established by this project: https://arxiv.org/abs/1812.11118');
}
// 16
{
 const p=data.m2_budget_context.rows;const s=page('Compute and optimizer choices affect width rankings','M2: synthetic n = 1,000. Compare test excess risk at fixed compute and in full-batch GD runs.');
 chart(s,p.map(r=>String(r.width)),[series('Low SGD',p.map(r=>r.M2_sgd_low.mean),C.blue),series('High SGD',p.map(r=>r.M2_sgd_high.mean),C.orange),series('GD, all runs',p.map(r=>r.M2_gd_convergence.mean),C.green)],'Test excess risk');
 rail(s);stat(s,'GD networks meeting criterion','8 / 30',230,{size:46,color:C.green});
 text(s,'All 6 linear GD fits converge.\nGD also changes rate, momentum\nand stopping policy.',900,398,300,145,24);
 takeaway(s,'Better training optimization can accompany worse generalization.');
 foot(s,'Low / high ceilings: 1.112 / 4.414 billion gradient MAdds. GD means include capped runs.');
 P(s,'This is the original M2 114-model study. At width 64, more SGD compute reduces training MSE from .03055 to .00584, but increases test excess risk from .04605 to .11124. GD/SGD comparisons change multiple optimization settings and cannot isolate training time alone. The eight network plus six linear convergence counts must not be misreported as fourteen networks.');
}
// 17
{
 const a=dx.D1,b=dx.D2;const s=page('D1 and D2 separate representation from optimization','D1 asks whether the student is too narrow. D2 asks whether a low-budget fit needs more optimization.');
 text(s,'D1: synthetic, 4-unit student',70,221,530,45,29,true,C.green);
 table(s,[['Condition','Test MSE'],['Base width 4',f(a.base.test.mean)],['Widen to 16',f(a.variants.width16.test.mean)],['10 times more epochs',f(a.variants.more_steps.test.mean)]],{x:64,y:283,w:540,h:240,widths:[350,190],size:25});
 text(s,'D2: synthetic, width 64',700,221,510,45,29,true,C.green);
 table(s,[['Condition','Train MSE','Test MSE'],['Low budget',f(b.base.train.mean),f(b.base.test.mean)],['More compute',f(b.variants.more_budget.train.mean),f(b.variants.more_budget.test.mean)],['Tuned rate',f(b.variants.tuned_rate.train.mean),f(b.variants.tuned_rate.test.mean)]],{x:694,y:283,w:522,h:240,widths:[230,146,146],size:23});
 takeaway(s,'D1 widening helps test MSE. D2 compares training progress with held-out response.');
 foot(s,'D1 also tests more data and width 32. D2 also tests wider models at the low compute ceiling.');
 P(s,'D1 compares a four-unit student with a fixed sixteen-unit teacher. It holds the narrow rate fixed and includes more steps and more data as controls. Widening intervals exclude zero, but strict gradient convergence is unresolved. D2 uses the M2 low/high ceilings at width64, a validation-tuned low-budget rate, and a width256 low-budget negative control. More compute targets training optimization; it need not improve test prediction. The full F10 panel and report retain all controls, paired intervals and gradient evidence.');
}
// 18
{
 const a=dx.D4,b=dx.D5,c=dx.D6;
 const s=page('D4, D5 and D6 test explanations with controls','A useful intervention is evidence about a response, not proof that its proposed cause is unique.');
 table(s,[['Case and setup','Interventions','Negative control'],['D4: synthetic overfit\n256 units, n=100','Selected L2 / early stop\nMore training samples','More epochs'],['D5: narrow classifier\n2 hidden units, n=1000','Widen to 16 units','More epochs'],['D6: Fashion overfit\n256 units, n=300','Selected L2 / early stop\nMore training samples','Widen to 512 units']],{y:226,h:320,widths:[380,470,302],size:24});
 text(s,`D5 test accuracy: ${pct(b.base.test.mean)} to ${pct(b.variants.width16.test.mean)}`,72,570,1128,47,31,true,C.green);
 foot(s,'D5 mean test CE rises, but its change interval includes zero. Two hidden units can still produce ten logits.');
 P(s,'D4 and D6 reuse the selected regularization cells and add more-data controls, with extra epochs or extra width as negative controls. Read their paired F10 changes together with stopping and gradient evidence. D5 widens from two to sixteen hidden units at a fixed narrow-model rate. Accuracy improves from 36.3% to72.9%, while mean test CE changes from1.469 to1.588 with an interval including zero. This distinguishes correct top labels from the quality of probability assignments. Two hidden units feeding ten outputs is not a mathematical impossibility. Detailed D1/D5 explanations also remain in the separate M3 presentation.');
}
// 19
{
 const s=page('Limits that change the strength of the conclusions');
 const rows=[['Three independent data samples','Initialization repeats are averaged first. Intervals are wide and exploratory.'],['Strict convergence remains limited','Caps and validation stops are reported separately from the numerical criterion.'],['Later studies reuse the holdout','Their settings are frozen before scoring, but this is not a new confirmatory test.'],['Preprocessing and budgets matter','PCA changes with training size. Wider models spend more work per epoch.']];
 rows.forEach(([title,body],i)=>{const y=191+i*101;text(s,title,70,y,1136,40,29,true,C.green);text(s,body,72,y+44,1136,51,25);});
 foot(s,'H2/F12, the full width-by-size heatmap and the main ReLU comparison are explicitly excluded from scope.');
 P(s,'Do not convert capped optimization into a representation theorem. Original M3 main convergence is0/72 and its size extension0/24. Completion statistics additionally check the criterion at the selected checkpoint, separate from the stopping reason. Random features reuse the network rate without a separate pilot. Fit seconds depend on CPU load, while the gradient-MAdd proxy excludes monitoring and I/O. H1 uses one fixed teacher and coarse tested widths. The fixed-validation-size check is an isolation check at fixed settings, not a proof of tuning robustness.');
}
// 20
{
 const s=page('What the completed project supports');
 const rows=[['Correct gradients are testable','Finite-difference reliability and planted bugs establish a measured check.'],['Fit and generalization are different','More width, more data and regularization can change them differently.'],['Random labels can be memorized','A training fit does not establish a population relationship.'],['Diagnoses need controls','Budget, gradient evidence and negative controls qualify causal claims.']];
 rows.forEach(([title,body],i)=>{const y=190+i*101;text(s,title,72,y,1135,40,31,true,C.green);text(s,body,74,y+46,1130,51,25,false,C.sub);});
 foot(s,'Complete retained reduced scope, with all raw attempts, frozen choices, uncertainty and limitations preserved.');
 P(s,'Close by answering the five research questions rather than claiming width always helps or regularization always improves every cell. The project includes the original studies plus the completion experiments and a final held-out matched study. The report contains full paired results, parameter tables, per-run stopping/costs and evaluator provenance. The following two slides are backup evidence for questions.');
}
// 21
{
 const s=page('Backup: paired regularization effects','Change is B or C minus A on unpenalized test loss. Negative is better.',true);
 const rows=[['Cell / method','Mean change','95% paired interval']];
 for(const cell of cells)for(const arm of ['B','C']){const d=comp.regularization[cell][arm].paired_test_change;rows.push([cellLabels[cell]+' / '+arm,f(d.mean,5),`[${d.ci95.map(v=>f(v,5)).join(', ')}]`]);}
 table(s,rows,{y:221,h:414,widths:[500,220,432],size:20});
 foot(s,'Synthetic uses MSE, Fashion-MNIST uses CE. Three data-seed differences, two degrees of freedom, no multiplicity correction.');
 P(s,'The replication unit is the independent data seed. Average two initializations inside each seed, compute paired changes and form the Student t interval. An interval crossing zero is uncertain at this replication count, not proof of exactly zero effect.');
}
// 22
{
 const s=page('Backup: frozen choices and evaluation provenance','Every final completion model is checked against a committed training digest before the evaluator scores it.',true);
 table(s,[['Cell','Selected L2','Rate policy'],...cells.map(k=>[cellLabels[k],String(comp.selection.regularization[k].weight_decay),'Original per-width rate'])],{y:224,h:268,widths:[450,230,472],size:25});
 text(s,`${comp.final_attempts} selected completion models; validation patience 20`,72,529,1128,44,29,true,C.green);
 text(s,`Completion evaluator freeze: ${comp.audit.freeze_commit.slice(0,12)}`,72,585,1128,44,27);
 foot(s,'The original M2, M3 and M5 studies remain separate. Full audits, code versions and test checksums are in the repository.');
 P(s,'Regularization penalties and D2 rate are fixed using validation only. The completion result manifest protects both configs and training records, and checkpoint hashes are checked before scoring. The validation-size check uses its own audit. The reports and all retained figures reproduce from stored scored records without loading test data or checkpoints. Model weights/data caches remain local and ignored in Git.');
}
for(const [i,s] of presentation.slides.items.entries()){
 const p=await presentation.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(build,`slide-${i+1}.png`),new Uint8Array(await p.arrayBuffer()));
}
const candidatePath=path.join(build,'candidate.pptx');await(await PresentationFile.exportPptx(presentation)).save(candidatePath);
const finalPath=path.resolve(process.env.M3_FINAL_PPTX || 'report/slides/project9_final.pptx');await fs.mkdir(path.dirname(finalPath),{recursive:true});
const unique=a=>[...new Set(a)];
const result=await finalizePresentation({workspaceDir,candidatePath,finalPath,pythonExecutable:process.env.M3_RUNTIME_PYTHON,
 integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...unique(tableOwners).flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:22,requiredNativeTableOwnerSlides:unique(tableOwners),requiredNativeChartOwnerSlides:unique(chartOwners),materializeLiteralChartWorkbooks:true,verifyArtifactToolImport:true,fontPolicy:{basis:'design',families:['Arial']},receiptPath:path.join(build,'validation.json')});
console.log(JSON.stringify({finalPath:result.finalPath,receiptPath:result.receiptPath,slides:presentation.slides.items.length,charts:unique(chartOwners),tables:unique(tableOwners)}));
