// lib/main.dart
import 'dart:convert';
import 'dart:math';
import 'dart:io';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

void main() => runApp(MyApp());

// === SET YOUR API URL HERE ===
// If your API is deployed (Render / Railway) use the full HTTPS URL, e.g.
// const String API_URL = "https://your-service.onrender.com/predict";
//
// If you're testing against a local FastAPI server from Android emulator use:
// const String API_URL = "http://10.0.2.2:8080/predict";
//
// If using iOS simulator, localhost works: http://127.0.0.1:8080/predict
const String API_URL = "https://fyp-1rbs.onrender.com/predict";

class MyApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(title: 'Heart Health', home: PredictFormPage());
  }
}

class PredictFormPage extends StatefulWidget {
  @override
  _PredictFormPageState createState() => _PredictFormPageState();
}

class _PredictFormPageState extends State<PredictFormPage> {
  final _formKey = GlobalKey<FormState>();

  final nameCtl = TextEditingController();
  final heightCtl = TextEditingController(text: "170");
  final weightCtl = TextEditingController(text: "70");
  final ageCtl = TextEditingController(text: "50");

  int sex = 1;
  int cp = 0;
  double trestbps = 130;
  double chol = 240;
  int fbs = 0;
  int restecg = 0;
  double thalach = 150;
  int exang = 0;
  double oldpeak = 1.0;
  int slope = 1;
  int ca = 0;
  int thal = 2;

  bool loading = false;
  Map<String, dynamic>? lastResult;

  double parseDouble(String s, [double fallback = 0.0]) => double.tryParse(s) ?? fallback;

  Future<void> submit() async {
    if (!_formKey.currentState!.validate()) return;
    setState(() => loading = true);

    final payload = {
      "age": int.tryParse(ageCtl.text) ?? 50,
      "sex": sex,
      "cp": cp,
      "trestbps": trestbps,
      "chol": chol,
      "fbs": fbs,
      "restecg": restecg,
      "thalach": thalach,
      "exang": exang,
      "oldpeak": oldpeak,
      "slope": slope,
      "ca": ca,
      "thal": thal,
      "name": nameCtl.text ?? "",
      "weight_kg": parseDouble(weightCtl.text, 70.0),
      "height_cm": parseDouble(heightCtl.text, 170.0),
    };

    try {
      final uri = Uri.parse(API_URL);
      final res = await http.post(uri,
          headers: {"Content-Type": "application/json"},
          body: jsonEncode(payload)).timeout(Duration(seconds: 15));

      if (res.statusCode == 200) {
        final data = jsonDecode(res.body) as Map<String, dynamic>;
        setState(() => lastResult = data);
      } else {
        final text = res.body;
        _showSnack("Server error ${res.statusCode}: $text");
      }
    } on SocketException {
      _showSnack("Network error: device cannot reach server");
    } on Exception catch (e) {
      _showSnack("Request error: $e");
    } finally {
      setState(() => loading = false);
    }
  }

  void _showSnack(String text) {
    ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(text)));
  }

  Widget numberField(String label, TextEditingController ctl, {String? hint}) {
    return TextFormField(
      controller: ctl,
      keyboardType: TextInputType.number,
      decoration: InputDecoration(labelText: label, hintText: hint),
      validator: (v) => (v == null || v.isEmpty) ? 'Required' : null,
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("Heart Health Assistant")),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: EdgeInsets.all(14),
          child: Column(
            children: [
              Form(
                key: _formKey,
                child: Column(children: [
                  TextFormField(controller: nameCtl, decoration: InputDecoration(labelText: "Name (optional)")),
                  Row(children: [
                    Expanded(child: numberField("Height (cm)", heightCtl)),
                    SizedBox(width: 8),
                    Expanded(child: numberField("Weight (kg)", weightCtl)),
                  ]),
                  Row(children: [
                    Expanded(child: numberField("Age", ageCtl)),
                    SizedBox(width: 8),
                    Expanded(
                      child: DropdownButtonFormField<int>(
                        value: sex,
                        decoration: InputDecoration(labelText: "Sex"),
                        items: [
                          DropdownMenuItem(child: Text("Male"), value: 1),
                          DropdownMenuItem(child: Text("Female"), value: 0),
                        ],
                        onChanged: (v) => setState(() => sex = v ?? 1),
                      ),
                    ),
                  ]),
                  SizedBox(height: 8),
                  DropdownButtonFormField<int>(
                    value: cp,
                    decoration: InputDecoration(labelText: "Chest pain type"),
                    items: [
                      DropdownMenuItem(child: Text("Typical (0)"), value: 0),
                      DropdownMenuItem(child: Text("Atypical (1)"), value: 1),
                      DropdownMenuItem(child: Text("Non-anginal (2)"), value: 2),
                      DropdownMenuItem(child: Text("Asymptomatic (3)"), value: 3),
                    ],
                    onChanged: (v) => setState(() => cp = v ?? 0),
                  ),
                  SizedBox(height: 8),
                  Text("Resting BP: ${trestbps.toInt()}"),
                  Slider(min: 80, max: 200, value: trestbps, onChanged: (v) => setState(() => trestbps = v)),
                  SizedBox(height: 8),
                  Text("Cholesterol: ${chol.toInt()}"),
                  Slider(min: 100, max: 600, value: chol, onChanged: (v) => setState(() => chol = v)),
                  SizedBox(height: 8),
                  Text("Max Heart Rate: ${thalach.toInt()}"),
                  Slider(min: 60, max: 220, value: thalach, onChanged: (v) => setState(() => thalach = v)),
                  SizedBox(height: 8),
                  Row(children: [
                    Expanded(
                      child: DropdownButtonFormField<int>(
                        value: exang,
                        decoration: InputDecoration(labelText: "Exercise angina"),
                        items: [
                          DropdownMenuItem(child: Text("No (0)"), value: 0),
                          DropdownMenuItem(child: Text("Yes (1)"), value: 1),
                        ],
                        onChanged: (v) => setState(() => exang = v ?? 0),
                      ),
                    ),
                    SizedBox(width: 8),
                    Expanded(
                      child: DropdownButtonFormField<int>(
                        value: fbs,
                        decoration: InputDecoration(labelText: "FBS>120"),
                        items: [
                          DropdownMenuItem(child: Text("No (0)"), value: 0),
                          DropdownMenuItem(child: Text("Yes (1)"), value: 1),
                        ],
                        onChanged: (v) => setState(() => fbs = v ?? 0),
                      ),
                    ),
                  ]),
                  SizedBox(height: 10),
                  loading ? CircularProgressIndicator() : ElevatedButton(onPressed: submit, child: Text("Run Assessment")),
                ]),
              ),
              SizedBox(height: 20),
              if (lastResult != null) ResultCard(result: lastResult!),
            ],
          ),
        ),
      ),
    );
  }
}

class ResultCard extends StatelessWidget {
  final Map<String, dynamic> result;
  ResultCard({required this.result});
  @override
  Widget build(BuildContext context) {
    final probPct = (result["probability"] ?? 0.0) * 100.0;
    return Card(
      margin: EdgeInsets.symmetric(vertical: 6),
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text("Prediction: ${result["prediction"] == 1 ? "Heart disease likely" : "No heart disease indicated"}",
              style: TextStyle(fontWeight: FontWeight.bold)),
          SizedBox(height: 6),
          Text("Probability: ${probPct.toStringAsFixed(1)}%"),
          SizedBox(height: 6),
          Text("Risk level: ${result["risk_level"] ?? 'N/A'}"),
          SizedBox(height: 6),
          if (result["bmi"] != null) Text("BMI: ${result["bmi"]} (${result["bmi_category"]})"),
          SizedBox(height: 8),
          Text("Insights:", style: TextStyle(fontWeight: FontWeight.bold)),
          Text(result["insights"]?.toString() ?? "No insights"),
        ]),
      ),
    );
  }
}
