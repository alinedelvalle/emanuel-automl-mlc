package baselines;


import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.IOException;
import java.io.ObjectOutputStream;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.List;

import mulan.classifier.InvalidDataException;
import mulan.classifier.ModelInitializationException;
import mulan.classifier.MultiLabelOutput;
import mulan.classifier.lazy.IBLR_ML;
import mulan.data.InvalidDataFormatException;
import mulan.data.MultiLabelInstances;
import mulan.evaluation.Evaluation;
import mulan.evaluation.Evaluator;
import mulan.evaluation.measure.HammingLoss;
import mulan.evaluation.measure.MacroFMeasure;
import mulan.evaluation.measure.Measure;
import weka.core.Instance;

public class iblr_algorithm {

	// Funções para calacular macro f-score

	public static void print(int array2d[][]) {
		for (int row[] : array2d)
			System.out.println(Arrays.toString(row));
	}
	

	public static int[][] getYTest(MultiLabelInstances test) {
		int c, l;

		int index_labels[] = test.getLabelIndices();

		int labels[][] = new int[test.getNumInstances()][test.getNumLabels()];

		c = 0;
		for (int id : index_labels) {
			l = 0;
			for (Instance inst : test.getDataSet()) {
				labels[l][c] = (int) inst.value(id);
				l++;
			}
			c++;
		}

		return labels;

	}

	
	public static int[][] getPredictions(IBLR_ML model, MultiLabelInstances test) throws InvalidDataException, ModelInitializationException, Exception {
		int j = 0;
		MultiLabelOutput mlo = null;

		boolean predictions[][] = new boolean[test.getNumInstances()][test.getNumLabels()];

		for (Instance inst : test.getDataSet()) {
			mlo = model.makePrediction(inst);
			predictions[j] = mlo.getBipartition();
			j++;
		}

		int predictions2[][] = new int[test.getNumInstances()][test.getNumLabels()];
		for (int i = 0; i < test.getNumInstances(); i++) {
			for (j = 0; j < test.getNumLabels(); j++) {
				if (predictions[i][j])
					predictions2[i][j] = 1;
				else
					predictions2[i][j] = 0;
			}
		}

		return predictions2;
	}
	

	public static int[] TP(int yTest[][], int predict[][]) {
		int tp[] = new int[yTest[0].length];

		for (int c = 0; c < yTest[0].length; c++) {
			for (int l = 0; l < yTest.length; l++) {

				if ((yTest[l][c] == 1) && (predict[l][c] == 1)) {
					tp[c]++;
				}
			}
		}

		return tp;
	}
	

	public static int[] FP(int yTest[][], int predict[][]) {
		int fp[] = new int[yTest[0].length];

		for (int c = 0; c < yTest[0].length; c++) {
			for (int l = 0; l < yTest.length; l++) {

				if ((yTest[l][c] == 0) && (predict[l][c] == 1)) {
					fp[c]++;
				}
			}
		}

		return fp;
	}
	

	public static int[] TN(int yTest[][], int predict[][]) {
		int tn[] = new int[yTest[0].length];

		for (int c = 0; c < yTest[0].length; c++) {
			for (int l = 0; l < yTest.length; l++) {

				if ((yTest[l][c] == 0) && (predict[l][c] == 0)) {
					tn[c]++;
				}
			}
		}

		return tn;
	}

	
	public static int[] FN(int yTest[][], int predict[][]) {
		int fn[] = new int[yTest[0].length];

		for (int c = 0; c < yTest[0].length; c++) {
			for (int l = 0; l < yTest.length; l++) {

				if ((yTest[l][c] == 1) && (predict[l][c] == 0)) {
					fn[c]++;
				}
			}
		}

		return fn;
	}
	

	public static double fScoreMacro(int yTest[][], int predictions[][]) {
		int tp[] = TP(yTest, predictions);
		int fp[] = FP(yTest, predictions);
		int fn[] = FN(yTest, predictions);

		double dividendo, f1, f1_total = 0;
		int labels = tp.length;

		for (int i = 0; i < labels; i++) {
			dividendo = 2 * tp[i] + fp[i] + fn[i];
			if (dividendo == 0)
				f1 = 0.0;
			else
				f1 = (double) (2 * tp[i]) / (2 * tp[i] + fp[i] + fn[i]);

			f1_total += f1;
		}

		return f1_total / labels;
	}
	
	
	public static double hammingLOss(int yTest[][], int predictions[][]) {
		int N = yTest.length;
		int labels = yTest[0].length;

		double hml = 0;

		for (int i = 0; i < N; i++) {
			for (int j = 0; j < labels; j++) {
			
				if (yTest[i][j] != predictions[i][j])
					hml += 1;
			}
		}

		return hml / (N*labels);
	}

	// ----------------------------------------------------------------------------------------------------------------------------------

	public static void MetricsToCSV(boolean is_first, int k, String dataset, double model_size, double f1, double f1_mulan, double hml, double hml_mulan, double train_time, double predict_time, String path) {
		try {
			FileWriter myWriter = new FileWriter(path, true);

			if (is_first) {
				myWriter.write("dataset,");
				myWriter.write("k,");
				myWriter.write("Model size,");
				myWriter.write("Macro F1-score,");
				myWriter.write("Macro F1-score (MULAN),");
				myWriter.write("Hamming Loss,");
				myWriter.write("Hamming Loss (MULAN),");
				myWriter.write("Train time,");
				myWriter.write("Pedict time\n");
			}

			myWriter.write(dataset + ",");
			myWriter.write(k + ",");
			myWriter.write(model_size + ",");
			myWriter.write(f1 + ",");
			myWriter.write(f1_mulan + ",");
			myWriter.write(hml + ",");
			myWriter.write(hml_mulan + ",");
			myWriter.write(train_time + ",");
			myWriter.write(predict_time + "\n");

			myWriter.close();

		} catch (IOException e) {

			e.printStackTrace();

		}
	}
	
	
	
	public static void PredictionsToCSV(int[][] predictions, String path) {

	    try (BufferedWriter writer = new BufferedWriter(new FileWriter(path))) {

	        for (int[] vector : predictions) {

	            for (int i = 0; i < vector.length; i++) {
	                writer.write(String.valueOf(vector[i]));

	                // evita vírgula no final
	                if (i < vector.length - 1) {
	                    writer.write(",");
	                }
	            }

	            writer.newLine();
	        }

	    } catch (IOException e) {
	        e.printStackTrace();
	    }
	}

	// ----------------------------------------------------------------------------------------------------------------------------------

	public static void main(String[] args) {
		int n_labels, run;
		String project, dataset;

		if (args.length > 0) {
			run = Integer.parseInt(args[0]);
			n_labels = Integer.parseInt(args[1]);
			dataset = args[2];
			project = args[3];
		} else {
			run = 1;
			n_labels = 7;
			dataset = "flags";
			project = System.getProperty("user.dir");
		}

		int KA = 3;
		boolean is_first=true;
		long model_size;
		double f1, f1_mulan, train_time, predict_time, start_time, end_time, hml, hml_mulan;


		System.out.println(n_labels + ", " + dataset + ", " + project);

		new File(project + "/results/predictions").mkdirs();
		
		for (int k = 0; k < KA; k++) {
			try {
				// dataset
				MultiLabelInstances train = new MultiLabelInstances(project+ "/datasets/" + dataset + "/evaluation/" + dataset + "_fold" + k + "_train.arff", n_labels);
				MultiLabelInstances test = new MultiLabelInstances(project+ "/datasets/" + dataset + "/evaluation/" + dataset + "_fold" + k + "_test.arff", n_labels);
				System.out.println("Instances: " + train.getNumInstances() + ", Labels: " + train.getNumLabels() + ", Card: " + train.getCardinality());
				System.out.println("Instances: " + test.getNumInstances() + ", Labels: " + test.getNumLabels() + ", Card: " + test.getCardinality());

				// IBLR+: true, nn = 10
				IBLR_ML model = new IBLR_ML(10, true);
				start_time = System.currentTimeMillis();
				model.build(train);
				end_time = System.currentTimeMillis();
				train_time = (end_time - start_time) / 1000;

				// save model in binary file
				File tempFile = File.createTempFile("model", ".tmp");
				FileOutputStream fos = new FileOutputStream(tempFile);
				ObjectOutputStream oos = new ObjectOutputStream(fos);
				oos.writeObject(model);
				oos.flush();
				oos.close();

				model_size = Files.size(tempFile.toPath());
				tempFile.deleteOnExit();

				// macro f-score
				start_time = System.currentTimeMillis();
				int predictions[][] = getPredictions(model, test);
				int yTest[][] = getYTest(test);
				f1 = fScoreMacro(yTest, predictions);
				hml = hammingLOss(yTest, predictions);
				end_time = System.currentTimeMillis();
				predict_time = (end_time - start_time) / 1000;
				
				// measures - mulan
				Evaluator evaluator = new Evaluator();
				List<Measure> metrics = Arrays.asList(new MacroFMeasure(n_labels));
				f1_mulan = evaluator.evaluate(model, test, metrics).getMeasures().get(0).getValue();
				List<Measure> metrics2 = Arrays.asList(new HammingLoss());
				
				Evaluation evaluationResult = evaluator.evaluate(model, test, metrics2);
				hml_mulan = evaluationResult.getMeasures().get(0).getValue();
				
				System.out.println(model_size + ", " + f1 + ", " + f1_mulan);
				System.out.println(hml + ", " + hml_mulan);
				System.out.println("-----");
				
				// save
				MetricsToCSV(is_first, k, dataset, model_size, f1, f1_mulan, hml, hml_mulan, train_time, predict_time, project + "/results/"+ dataset + "-iblr"+run+".csv");
				is_first = false;

				PredictionsToCSV(predictions, project + "/results/predictions/"+ dataset + "-pred-run"+run+"-k"+k+".csv");
			} catch (InvalidDataFormatException e) {

				e.printStackTrace();

			} catch (Exception e) {

				e.printStackTrace();

			}

		}

	}

}
