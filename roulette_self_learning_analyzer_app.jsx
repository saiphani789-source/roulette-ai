import React, { useState, useMemo, useEffect } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { BarChart, Bar, XAxis, YAxis, Tooltip } from "recharts";
import * as tf from "@tensorflow/tfjs";

const numbers = Array.from({ length: 37 }, (_, i) => i);

function getSector(n) {
  if (n === 0) return "green";
  if (n <= 18) return "low";
  return "high";
}

function getDozen(n) {
  if (n === 0) return "zero";
  if (n <= 12) return "D1";
  if (n <= 24) return "D2";
  return "D3";
}

export default function App() {
  const [input, setInput] = useState("");
  const [spins, setSpins] = useState([]);
  const [bankroll, setBankroll] = useState(1000);
  const [betSize, setBetSize] = useState(10);
  const [model, setModel] = useState(null);
  const [confidence, setConfidence] = useState(0);
  const [lastResult, setLastResult] = useState("");

  useEffect(() => {
    async function initTF() {
      await tf.setBackend("webgl");
      const m = tf.sequential();
      m.add(tf.layers.dense({ units: 64, inputShape: [10], activation: "relu" }));
      m.add(tf.layers.dense({ units: 32, activation: "relu" }));
      m.add(tf.layers.dense({ units: 3, activation: "softmax" }));
      m.compile({ optimizer: "adam", loss: "categoricalCrossentropy" });
      setModel(m);
    }
    initTF();
  }, []);

  const trainModel = async () => {
    if (!model || spins.length < 25) return;

    const xs = [];
    const ys = [];

    for (let i = 0; i < spins.length - 10; i++) {
      const seq = spins.slice(i, i + 10).map(n => n / 36);
      const next = getSector(spins[i + 10]);
      const label = next === "low" ? [1,0,0] : next === "high" ? [0,1,0] : [0,0,1];
      xs.push(seq);
      ys.push(label);
    }

    await model.fit(tf.tensor(xs), tf.tensor(ys), { epochs: 5, verbose: 0 });
  };

  const addSpin = async () => {
    const n = parseInt(input);
    if (!isNaN(n) && n >= 0 && n <= 36) {
      const updated = [n, ...spins].slice(0, 500);
      setSpins(updated);
      setInput("");

      // simulate bet
      const prediction = getPrediction(updated);
      if (prediction) {
        const actual = getSector(n);
        if (prediction === actual) {
          setBankroll(b => b + betSize);
          setLastResult("WIN");
        } else {
          setBankroll(b => b - betSize);
          setLastResult("LOSS");
        }
      }

      await trainModel();
    }
  };

  const getPrediction = (data) => {
    if (!model || data.length < 10) return null;

    const inputSeq = data.slice(0, 10).map(n => n / 36);
    const pred = model.predict(tf.tensor([inputSeq]));
    const probs = pred.dataSync();

    const total = probs[0] + probs[1] + probs[2];
    const normalized = {
      low: probs[0]/total,
      high: probs[1]/total,
      green: probs[2]/total
    };

    const best = Object.entries(normalized).sort((a,b)=>b[1]-a[1])[0];
    setConfidence(Math.round(best[1]*100));

    return best[0];
  };

  const analysis = useMemo(() => {
    const freq = Array(37).fill(0);

    spins.forEach(n => freq[n]++);

    return { freq };
  }, [spins]);

  const chartData = numbers.map(n => ({ number: n, count: analysis.freq[n] }));

  return (
    <div className="p-4 grid gap-4">

      <Card>
        <CardContent className="p-4 flex gap-2">
          <Input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Enter spin (0-36)" />
          <Button onClick={addSpin}>Add Spin</Button>
        </CardContent>
      </Card>

      <Card>
        <CardContent className="p-4">
          <h2>💰 Bankroll</h2>
          <div>Balance: {bankroll}</div>
          <div>Last Result: {lastResult}</div>
        </CardContent>
      </Card>

      <Card>
        <CardContent className="p-4 flex gap-2">
          <Input type="number" value={betSize} onChange={(e)=>setBetSize(Number(e.target.value))} />
        </CardContent>
      </Card>

      <Card>
        <CardContent className="p-4">
          <h2>🎯 AI Prediction Confidence</h2>
          <div>{confidence}%</div>
        </CardContent>
      </Card>

      <Card>
        <CardContent className="p-4">
          <h2>📊 Frequency</h2>
          <BarChart width={600} height={300} data={chartData}>
            <XAxis dataKey="number" />
            <YAxis />
            <Tooltip />
            <Bar dataKey="count" />
          </BarChart>
        </CardContent>
      </Card>

    </div>
  );
}
