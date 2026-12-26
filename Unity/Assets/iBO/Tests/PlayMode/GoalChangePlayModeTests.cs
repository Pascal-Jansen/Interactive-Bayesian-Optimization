using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using BayesianOptimization.Scripts;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;

namespace BayesianOptimization.Tests.PlayMode
{
    /// <summary>
    /// Runs a study against the real Python optimizer. Explicit because it needs an interpreter with the packages of
    /// requirements.txt; set IBO_TEST_PYTHON to its path and select the test by name.
    /// </summary>
    public class GoalChangePlayModeTests
    {
        private const int SamplingIterations = 4;
        private const int Iterations = 12;
        private const int GoalChangeIteration = 8;
        private const int WaitSeconds = 180;

        [UnityTest, Timeout(600000), Explicit("Starts the Python optimizer (IBO_TEST_PYTHON).")]
        public IEnumerator GoalChangeReachesPythonAndMovesTheDesigns()
        {
            string python = Environment.GetEnvironmentVariable("IBO_TEST_PYTHON");
            Assert.That(python, Is.Not.Null.And.Not.Empty, "Set IBO_TEST_PYTHON to the optimizer's interpreter.");

            string logRoot = Path.Combine(Path.GetTempPath(), "ibo-goal-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(logRoot);
            int port = FreePort();
            var target = new GameObject("GoalChangeStudy");
            target.SetActive(false);
            BoForUnityManager manager = CreateStudy(target, port);
            Process backend = null;
            var output = new List<string>();
            try
            {
                backend = StartBackend(python, port, logRoot, output);
                var clock = Stopwatch.StartNew();
                while (!Contains(output, "waiting for connection"))
                {
                    CheckBackend(backend, clock, output);
                    yield return null;
                }

                target.SetActive(true);
                yield return null; // Start of the manager
                // PythonStarter, which could install packages, is left out; this is what the manager runs once it is done.
                typeof(BoForUnityManager)
                    .GetMethod("PythonInitializationDone", BindingFlags.Instance | BindingFlags.NonPublic)
                    .Invoke(manager, null);

                var designs = new List<float>();
                while (designs.Count < Iterations)
                {
                    clock.Restart();
                    while (!manager.initialized || !manager.simulationRunning)
                    {
                        CheckBackend(backend, clock, output);
                        yield return null;
                    }
                    float pace = manager.parameters[0].value.Value;
                    designs.Add(pace);
                    if (designs.Count == GoalChangeIteration)
                        manager.SetGoalWeights(new Dictionary<string, float> { { "comfort", 0f }, { "learning", 1f } });
                    manager.objectives[0].value.values.Add(1f - (pace - 0.2f) * (pace - 0.2f));
                    manager.objectives[1].value.values.Add(1f - (pace - 0.8f) * (pace - 0.8f));
                    manager.OptimizationStart();
                }
                clock.Restart();
                while (!manager.optimizationFinished)
                {
                    Assert.That(clock.Elapsed.TotalSeconds, Is.LessThan(WaitSeconds), "Timed out.\n" + Join(output));
                    yield return null;
                }
                Assert.That(backend.WaitForExit(60000), Is.True, "The optimizer did not exit.");
                Assert.That(backend.ExitCode, Is.EqualTo(0), Join(output));

                string designText = "Designs: " + string.Join(", ", designs);
                UnityEngine.Debug.Log(designText);
                Assert.That(designs[GoalChangeIteration - 1], Is.EqualTo(0.2f).Within(0.1f), designText);
                Assert.That(designs[GoalChangeIteration], Is.GreaterThan(0.5f), designText);
                Assert.That(designs[Iterations - 1], Is.EqualTo(0.8f).Within(0.1f), designText);

                string log = Directory.GetFiles(logRoot, "GoalWeightsPerEvaluation.csv", SearchOption.AllDirectories).Single();
                string[][] rows = File.ReadAllLines(log).Select(line => line.Split(';')).ToArray();
                int learning = Array.IndexOf(rows[0], "learning");
                float[] logged = rows.Skip(1)
                    .Select(row => float.Parse(row[learning], System.Globalization.CultureInfo.InvariantCulture)).ToArray();
                Assert.That(logged, Is.EqualTo(Enumerable.Range(1, Iterations)
                    .Select(i => i < GoalChangeIteration ? 0f : 1f).ToArray()));
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(target);
                if (backend != null)
                {
                    if (!backend.HasExited)
                        backend.Kill();
                    backend.WaitForExit();
                    backend.Dispose();
                }
                Directory.Delete(logRoot, true);
            }
        }

        private static BoForUnityManager CreateStudy(GameObject target, int port)
        {
            target.AddComponent<MainThreadDispatcher>();
            target.AddComponent<SocketNetwork>();
            target.AddComponent<Optimizer>();
            var manager = target.AddComponent<BoForUnityManager>();
            manager.port = port;
            manager.userId = "goal-" + Guid.NewGuid().ToString("N");
            manager.optimizerBackend = BoForUnityManager.OptimizerBackend.BoTorch;
            manager.iterationAdvanceMode = BoForUnityManager.IterationAdvanceMode.Automatic;
            manager.reloadSceneOnIterationAdvance = false;
            manager.goalWeighting = true;
            manager.parameters = new List<ParameterEntry> { new ParameterEntry("pace", new ParameterArgs(0f, 1f)) };
            manager.objectives = new List<ObjectiveEntry>
            {
                new ObjectiveEntry("comfort", new ObjectiveArgs(0f, 1f, false, 1)),
                new ObjectiveEntry("learning", new ObjectiveArgs(0f, 1f, false, 1) { goalWeight = 0f })
            };
            manager.SetIterationBudget(SamplingIterations, Iterations - SamplingIterations);
            return manager;
        }

        private static Process StartBackend(string python, int port, string logRoot, List<string> output)
        {
            string folder = Path.Combine(Application.streamingAssetsPath, "BOData", "BayesianOptimization");
            var info = new ProcessStartInfo(python, "-u mobo.py")
            {
                WorkingDirectory = folder,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            info.EnvironmentVariables["BO_PORT"] = port.ToString(System.Globalization.CultureInfo.InvariantCulture);
            info.EnvironmentVariables["BO_LOG_ROOT"] = logRoot;
            info.EnvironmentVariables["PYTHONUTF8"] = "1";
            info.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
            var process = new Process { StartInfo = info };
            DataReceivedEventHandler collect = (_, line) =>
            {
                if (line.Data != null)
                    lock (output) output.Add(line.Data);
            };
            process.OutputDataReceived += collect;
            process.ErrorDataReceived += collect;
            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            return process;
        }

        private static void CheckBackend(Process backend, Stopwatch clock, List<string> output)
        {
            Assert.That(backend.HasExited, Is.False, "The optimizer stopped early.\n" + Join(output));
            Assert.That(clock.Elapsed.TotalSeconds, Is.LessThan(WaitSeconds), "Timed out.\n" + Join(output));
        }

        private static bool Contains(List<string> output, string text)
        {
            lock (output) return output.Any(line => line.Contains(text));
        }

        private static string Join(List<string> output)
        {
            lock (output) return string.Join("\n", output);
        }

        private static int FreePort()
        {
            var listener = new TcpListener(IPAddress.Loopback, 0);
            listener.Start();
            int port = ((IPEndPoint)listener.LocalEndpoint).Port;
            listener.Stop();
            return port;
        }
    }
}
