import AnalysisWorkspace from '../components/satquery/AnalysisWorkspace';

export default function Analysis() {
  return (
    <div className="analysis-page flex flex-col pt-4 w-full min-h-screen">
      <div className="px-6 md:px-8 max-w-[1600px] mx-auto w-full mb-2">
        <h1 className="text-2xl font-bold tracking-tight text-white font-geist uppercase">
          ANALYSIS WORKSPACE
        </h1>
        <p className="text-gray-400 mt-0.5 text-sm">
          Upload remote-sensing imagery and query it using natural language.
        </p>
      </div>
      
      <AnalysisWorkspace />
    </div>
  );
}
